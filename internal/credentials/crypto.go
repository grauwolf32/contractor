package credentials

import (
	"crypto/aes"
	"crypto/cipher"
	"crypto/hmac"
	cryptorand "crypto/rand"
	"crypto/sha256"
	"encoding/json"
	"fmt"
	"io"
	"log/slog"

	"github.com/grauwolf32/contractor/internal/contracts/llmgateway"
	"github.com/grauwolf32/contractor/internal/helpers/contentdigest"
)

type TokenCipher struct {
	aead           cipher.AEAD
	inputAEAD      cipher.AEAD
	checkpointAEAD cipher.AEAD
	inputMAC       [sha256.Size]byte
	keyID          string
	runtimeMACKey  [sha256.Size]byte
	random         io.Reader
}

func NewTokenCipher(key []byte) (*TokenCipher, error) {
	return newTokenCipher(key, cryptorand.Reader)
}

func newTokenCipher(key []byte, random io.Reader) (*TokenCipher, error) {
	if len(key) != 32 || random == nil {
		return nil, ErrKeyUnavailable
	}
	block, err := aes.NewCipher(key)
	if err != nil {
		return nil, ErrKeyUnavailable
	}
	aead, err := cipher.NewGCM(block)
	if err != nil || aead.NonceSize() != 12 {
		return nil, ErrKeyUnavailable
	}
	derivation := hmac.New(sha256.New, key)
	_, _ = derivation.Write([]byte("contractor/runtime-credential-create-mac/v1"))
	derivedMACKey := derivation.Sum(nil)
	var runtimeMACKey [sha256.Size]byte
	copy(runtimeMACKey[:], derivedMACKey)
	clear(derivedMACKey)
	inputAEAD, inputMAC, err := deriveInputKeys(key)
	if err != nil {
		return nil, err
	}
	checkpointKey := hmac.New(sha256.New, key)
	checkpointKey.Write([]byte("contractor/worker-checkpoint/body/v1"))
	keyBytes := checkpointKey.Sum(nil)
	defer clear(keyBytes)
	checkpointBlock, err := aes.NewCipher(keyBytes)
	if err != nil {
		return nil, ErrCrypto
	}
	checkpointAEAD, err := cipher.NewGCM(checkpointBlock)
	if err != nil {
		return nil, ErrCrypto
	}
	return &TokenCipher{checkpointAEAD: checkpointAEAD, inputAEAD: inputAEAD, inputMAC: inputMAC,
		aead: aead, keyID: contentdigest.Bytes(key),
		runtimeMACKey: runtimeMACKey, random: random,
	}, nil
}

func (c *TokenCipher) SealRuntimeCredential(
	credentialID string,
	material RuntimeCredentialMaterial,
) (EncryptedEnvelope, error) {
	if c == nil || c.aead == nil {
		return EncryptedEnvelope{}, ErrCredentialKeyUnavailable
	}
	if err := validateCredentialID(credentialID); err != nil || !validRuntimeCredentialKind(material.kind) ||
		len(material.canonical) == 0 || len(material.canonical) > MaximumRuntimePlaintextBytes {
		return EncryptedEnvelope{}, ErrRuntimeCredentialInvalid
	}
	aad, err := runtimeCredentialAAD(credentialID, material.kind)
	if err != nil {
		return EncryptedEnvelope{}, ErrCrypto
	}
	nonce := make([]byte, c.aead.NonceSize())
	if _, err := io.ReadFull(c.random, nonce); err != nil {
		return EncryptedEnvelope{}, ErrCrypto
	}
	plaintext := append([]byte(nil), material.canonical...)
	ciphertext := c.aead.Seal(nil, nonce, plaintext, aad)
	clear(plaintext)
	return EncryptedEnvelope{
		SchemaVersion: RuntimeCredentialSchemaVersion,
		KeyID:         c.keyID,
		Nonce:         append([]byte(nil), nonce...),
		Ciphertext:    append([]byte(nil), ciphertext...),
	}, nil
}

func (c *TokenCipher) OpenRuntimeCredential(
	credentialID string,
	kind RuntimeCredentialKind,
	envelope EncryptedEnvelope,
) (RuntimeCredentialMaterial, error) {
	if c == nil || c.aead == nil {
		return RuntimeCredentialMaterial{}, ErrCredentialKeyUnavailable
	}
	if err := validateCredentialID(credentialID); err != nil || !validRuntimeCredentialKind(kind) {
		return RuntimeCredentialMaterial{}, ErrRuntimeCredentialInvalid
	}
	if envelope.SchemaVersion != RuntimeCredentialSchemaVersion || envelope.KeyID != c.keyID ||
		len(envelope.Nonce) != c.aead.NonceSize() || len(envelope.Ciphertext) < c.aead.Overhead()+1 ||
		len(envelope.Ciphertext) > MaximumRuntimePlaintextBytes+c.aead.Overhead() {
		return RuntimeCredentialMaterial{}, ErrCrypto
	}
	aad, err := runtimeCredentialAAD(credentialID, kind)
	if err != nil {
		return RuntimeCredentialMaterial{}, ErrCrypto
	}
	plaintext, err := c.aead.Open(nil, envelope.Nonce, envelope.Ciphertext, aad)
	if err != nil {
		return RuntimeCredentialMaterial{}, ErrCrypto
	}
	material, materialErr := runtimeCredentialMaterialFromCanonical(kind, plaintext)
	clear(plaintext)
	if materialErr != nil {
		return RuntimeCredentialMaterial{}, ErrCrypto
	}
	return material, nil
}

func (c *TokenCipher) RuntimeCredentialRequestMAC(
	credentialID string,
	material RuntimeCredentialMaterial,
) ([]byte, error) {
	if c == nil || c.aead == nil {
		return nil, ErrCredentialKeyUnavailable
	}
	if err := validateCredentialID(credentialID); err != nil || !validRuntimeCredentialKind(material.kind) ||
		len(material.canonical) == 0 || len(material.canonical) > MaximumRuntimePlaintextBytes {
		return nil, ErrRuntimeCredentialInvalid
	}
	request, err := json.Marshal(struct {
		SchemaVersion string                `json:"schemaVersion"`
		CredentialID  string                `json:"credentialId"`
		Kind          RuntimeCredentialKind `json:"kind"`
		Material      json.RawMessage       `json:"material"`
	}{
		SchemaVersion: RuntimeCredentialSchemaVersion,
		CredentialID:  credentialID,
		Kind:          material.kind, Material: json.RawMessage(material.canonical),
	})
	if err != nil {
		return nil, ErrCrypto
	}
	authenticator := hmac.New(sha256.New, c.runtimeMACKey[:])
	_, _ = authenticator.Write(request)
	result := authenticator.Sum(nil)
	clear(request)
	return result, nil
}

func runtimeCredentialAAD(credentialID string, kind RuntimeCredentialKind) ([]byte, error) {
	return json.Marshal(struct {
		SchemaVersion string                `json:"schemaVersion"`
		CredentialID  string                `json:"credentialId"`
		Kind          RuntimeCredentialKind `json:"kind"`
	}{
		SchemaVersion: RuntimeCredentialSchemaVersion,
		CredentialID:  credentialID,
		Kind:          kind,
	})
}

func (c *TokenCipher) KeyID() string {
	if c == nil {
		return ""
	}
	return c.keyID
}

// TokenCipher redacts itself as a whole for every fmt verb and flag, for
// log/slog and for JSON (SEC-R88): its fields hold the derived MAC key and,
// behind the AEAD, the master key schedule. The methods have value receivers
// so that a copied cipher redacts too.
func (c TokenCipher) String() string   { return "credentials.TokenCipher([REDACTED])" }
func (c TokenCipher) GoString() string { return c.String() }
func (c TokenCipher) Format(state fmt.State, verb rune) {
	formatRedacted(state, verb, c.String(), c.GoString())
}
func (c TokenCipher) LogValue() slog.Value         { return slog.StringValue(c.String()) }
func (c TokenCipher) MarshalJSON() ([]byte, error) { return json.Marshal(c.String()) }

func (c *TokenCipher) Seal(
	credentialID string,
	gateway llmgateway.LLMGatewayConfigRef,
	token Token,
) (EncryptedEnvelope, error) {
	if c == nil || c.aead == nil {
		return EncryptedEnvelope{}, ErrCredentialKeyUnavailable
	}
	if err := validateCipherIdentity(credentialID, gateway); err != nil {
		return EncryptedEnvelope{}, err
	}
	if len(token.value) == 0 || len(token.value) > MaximumTokenBytes {
		return EncryptedEnvelope{}, fmt.Errorf("%w: token is outside the bounded envelope", ErrInvalid)
	}
	aad, err := credentialAAD(credentialID, gateway)
	if err != nil {
		return EncryptedEnvelope{}, ErrCrypto
	}
	nonce := make([]byte, c.aead.NonceSize())
	if _, err := io.ReadFull(c.random, nonce); err != nil {
		return EncryptedEnvelope{}, ErrCrypto
	}
	plaintext := []byte(token.value)
	ciphertext := c.aead.Seal(nil, nonce, plaintext, aad)
	for index := range plaintext {
		plaintext[index] = 0
	}
	return EncryptedEnvelope{
		SchemaVersion: CredentialSchemaVersion,
		KeyID:         c.keyID,
		Nonce:         append([]byte(nil), nonce...),
		Ciphertext:    append([]byte(nil), ciphertext...),
	}, nil
}

func (c *TokenCipher) Open(
	credentialID string,
	gateway llmgateway.LLMGatewayConfigRef,
	envelope EncryptedEnvelope,
) (Token, error) {
	if c == nil || c.aead == nil {
		return Token{}, ErrCredentialKeyUnavailable
	}
	if err := validateCipherIdentity(credentialID, gateway); err != nil {
		return Token{}, err
	}
	if envelope.SchemaVersion != CredentialSchemaVersion || envelope.KeyID != c.keyID ||
		len(envelope.Nonce) != c.aead.NonceSize() || len(envelope.Ciphertext) < c.aead.Overhead()+1 ||
		len(envelope.Ciphertext) > MaximumTokenBytes+c.aead.Overhead() {
		return Token{}, ErrCrypto
	}
	aad, err := credentialAAD(credentialID, gateway)
	if err != nil {
		return Token{}, ErrCrypto
	}
	plaintext, err := c.aead.Open(nil, envelope.Nonce, envelope.Ciphertext, aad)
	if err != nil {
		return Token{}, ErrCrypto
	}
	token, err := NewToken(string(plaintext))
	for index := range plaintext {
		plaintext[index] = 0
	}
	if err != nil {
		return Token{}, ErrCrypto
	}
	return token, nil
}

func validateCipherIdentity(credentialID string, gateway llmgateway.LLMGatewayConfigRef) error {
	if err := (llmgateway.LLMCredentialRef{CredentialID: credentialID}).Validate(); err != nil {
		return fmt.Errorf("%w: credential identity is invalid", ErrInvalid)
	}
	if err := gateway.ValidateRef(); err != nil {
		return fmt.Errorf("%w: Gateway identity is invalid", ErrInvalid)
	}
	return nil
}

func credentialAAD(credentialID string, gateway llmgateway.LLMGatewayConfigRef) ([]byte, error) {
	return json.Marshal(struct {
		SchemaVersion string                         `json:"schemaVersion"`
		CredentialID  string                         `json:"credentialId"`
		LLMGateway    llmgateway.LLMGatewayConfigRef `json:"llmGateway"`
	}{
		SchemaVersion: CredentialSchemaVersion,
		CredentialID:  credentialID,
		LLMGateway:    gateway,
	})
}
