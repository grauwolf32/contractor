package credentials

import (
	"bytes"
	"testing"
)

func TestHumanInputProtectedBodies(t *testing.T) {
	key := bytes.Repeat([]byte{7}, 32)
	c, err := NewTokenCipher(key)
	if err != nil {
		t.Fatal(err)
	}
	aad, body := []byte("owner/run/operation"), bytes.Repeat([]byte("both"), 1088)
	sealed, err := c.SealInput(body, aad)
	if err != nil || bytes.Contains(sealed, body) {
		t.Fatal("seal", err)
	}
	again, err := c.SealInput(body, aad)
	if err != nil || bytes.Equal(again, sealed) {
		t.Fatal("nonce reuse")
	}
	if raw, err := c.OpenInput(sealed, aad); err != nil || !bytes.Equal(raw, body) {
		t.Fatal("open", err)
	}
	if _, err := c.OpenInput(sealed, []byte("other")); err == nil {
		t.Fatal("owner substitution")
	}
	if _, err := c.SealInput(append(body, 1), aad); err == nil {
		t.Fatal("oversized input")
	}
	if _, err := c.aead.Open(nil, sealed[:12], sealed[12:], aad); err == nil {
		t.Fatal("key purpose alias")
	}
	sealed[12] ^= 1
	if _, err := c.OpenInput(sealed, aad); err == nil {
		t.Fatal("accepted corruption")
	}
}
