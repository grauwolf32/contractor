package credentials

import (
	"crypto/aes"
	"crypto/cipher"
	"crypto/hmac"
	"crypto/sha256"
	"encoding/hex"
	"io"
)

func deriveInputKeys(key []byte) (cipher.AEAD, [32]byte, error) {
	derive := func(purpose string) (out [32]byte) {
		mac := hmac.New(sha256.New, key)
		mac.Write([]byte("contractor/human-input/" + purpose + "/v1"))
		mac.Sum(out[:0])
		return
	}
	aesKey := derive("body")
	defer clear(aesKey[:])
	block, err := aes.NewCipher(aesKey[:])
	if err != nil {
		return nil, [32]byte{}, ErrCrypto
	}
	aead, err := cipher.NewGCM(block)
	return aead, derive("receipt"), err
}

func (c *TokenCipher) SealInput(body, aad []byte) ([]byte, error) {
	if c == nil {
		return nil, ErrKeyUnavailable
	}
	return c.sealPrivate(c.inputAEAD, 4352, body, aad)
}
func (c *TokenCipher) SealCheckpoint(body, aad []byte) ([]byte, error) {
	if c == nil {
		return nil, ErrKeyUnavailable
	}
	return c.sealPrivate(c.checkpointAEAD, 4<<20, body, aad)
}
func (c *TokenCipher) sealPrivate(a cipher.AEAD, limit int, body, aad []byte) ([]byte, error) {
	if a == nil {
		return nil, ErrKeyUnavailable
	}
	if len(body) == 0 || len(body) > limit || len(aad) == 0 {
		return nil, ErrCrypto
	}
	nonce := make([]byte, a.NonceSize())
	if _, err := io.ReadFull(c.random, nonce); err != nil {
		return nil, ErrCrypto
	}
	return a.Seal(nonce, nonce, body, aad), nil
}

func (c *TokenCipher) OpenInput(sealed, aad []byte) ([]byte, error) {
	if c == nil {
		return nil, ErrKeyUnavailable
	}
	return openPrivate(c.inputAEAD, 4352, sealed, aad)
}
func (c *TokenCipher) OpenCheckpoint(sealed, aad []byte) ([]byte, error) {
	if c == nil {
		return nil, ErrKeyUnavailable
	}
	return openPrivate(c.checkpointAEAD, 4<<20, sealed, aad)
}
func openPrivate(a cipher.AEAD, limit int, sealed, aad []byte) ([]byte, error) {
	if a == nil {
		return nil, ErrKeyUnavailable
	}
	n := a.NonceSize()
	size := len(sealed) - n - a.Overhead()
	if size < 1 || size > limit || len(aad) == 0 {
		return nil, ErrCrypto
	}
	body, err := a.Open(nil, sealed[:n], sealed[n:], aad)
	if err != nil {
		return nil, ErrCrypto
	}
	return body, nil
}

// InputDigest keeps low-entropy choices out of offline dictionary comparisons.
func (c *TokenCipher) InputDigest(body []byte) string {
	if c == nil || c.inputAEAD == nil {
		return ""
	}
	mac := hmac.New(sha256.New, c.inputMAC[:])
	mac.Write(body)
	return "sha256:" + hex.EncodeToString(mac.Sum(nil))
}
