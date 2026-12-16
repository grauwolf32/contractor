package runstore

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"slices"
	"time"

	"github.com/grauwolf32/contractor/internal/apierror"
	"github.com/grauwolf32/contractor/internal/config/resolved"
	"github.com/grauwolf32/contractor/internal/contracts"
	"github.com/grauwolf32/contractor/internal/helpers/strictjson"
	pg "github.com/grauwolf32/contractor/internal/persistence/postgres"
	"github.com/jackc/pgx/v5"
)

type InputCipher interface {
	SealCheckpoint(body, aad []byte) ([]byte, error)
	OpenCheckpoint(sealed, aad []byte) ([]byte, error)
	KeyID() string
	SealInput(body, aad []byte) ([]byte, error)
	OpenInput(sealed, aad []byte) ([]byte, error)
	InputDigest(body []byte) string
}

var (
	ErrInputCapacity    = errors.New("owner input capacity exhausted")
	ErrInputUnavailable = apierror.New(apierror.CredentialKeyUnavailable, "protected owner input unavailable")
)

// WithInputCipher limits decryption to the owner-facing and operation stores.
func (s *PostgresStore) WithInputCipher(c InputCipher) *PostgresStore {
	copy := *s
	copy.inputCipher = c
	return &copy
}

// VerifyInputKey rejects a restored database without the key that protects
// its pending requests and accepted decisions.
func (s *PostgresStore) VerifyInputKey(ctx context.Context) error {
	key := ""
	if s.inputCipher != nil {
		key = s.inputCipher.KeyID()
	}
	var mismatch bool
	if err := s.db.QueryRow(ctx, `SELECT EXISTS(SELECT 1 FROM workflow_runs WHERE input_key_id IS NOT NULL AND input_key_id<>$1)
 OR EXISTS(SELECT 1 FROM workflow_runs WHERE worker_checkpoint IS NOT NULL AND worker_checkpoint->>'keyId'<>$1)`, key).Scan(&mismatch); err != nil {
		return err
	}
	if mismatch {
		return ErrInputUnavailable
	}
	return nil
}

type HumanInput struct {
	RequestID string    `json:"requestId"`
	ExpiresAt time.Time `json:"expiresAt"`
	Question  string    `json:"question"`
	Options   []string  `json:"options"`
}
type InputReply struct {
	RequestID string `json:"requestId"`
	Choice    string `json:"choice"`
}
type InputAcceptance struct {
	Replayed   bool      `json:"-"`
	RequestID  string    `json:"requestId"`
	AcceptedAt time.Time `json:"acceptedAt"`
}

type inputBody struct {
	Form   resolved.HumanInputForm `json:"form"`
	Choice string                  `json:"choice,omitempty"`
}
type decision struct {
	owner, id, run, key string
	expires             time.Time
	remaining           int64
	answered            *time.Time
	body                inputBody
}

func (d decision) aad() []byte {
	data, _ := json.Marshal([]any{"run-input-v1", d.owner, d.run, d.id, d.key, d.expires.UnixMicro(), d.remaining, d.answered != nil})
	return data
}
func (d decision) seal(c InputCipher) ([]byte, error) {
	b, err := json.Marshal(d.body)
	if err != nil {
		return nil, ErrInvalid
	}
	defer clear(b)
	sealed, err := c.SealInput(b, d.aad())
	if err != nil {
		return nil, ErrInputUnavailable
	}
	return sealed, nil
}
func (s *PostgresStore) decision(ctx context.Context, run string) (decision, error) {
	d := decision{run: run}
	var sealed []byte
	err := s.db.QueryRow(ctx, readInputSQL, run).Scan(&d.owner, &d.id, &d.key, &sealed, &d.expires, &d.remaining, &d.answered)
	if errors.Is(err, pgx.ErrNoRows) {
		return decision{}, ErrConflict
	}
	if err != nil {
		return decision{}, err
	}
	if s.inputCipher == nil || d.key == "" || d.key != s.inputCipher.KeyID() {
		return decision{}, ErrInputUnavailable
	}
	b, err := s.inputCipher.OpenInput(sealed, d.aad())
	if err != nil {
		return decision{}, ErrInputUnavailable
	}
	defer clear(b)
	if !contracts.ValidResourceID(d.id) || strictjson.DecodeNonNull(b, &d.body) != nil || d.body.Form.Validate() != nil ||
		(d.answered == nil && d.body.Choice != "") || (d.answered != nil && !slices.Contains(d.body.Form.Options, d.body.Choice)) {
		return decision{}, ErrInputUnavailable
	}
	return d, nil
}

func (s *PostgresStore) PendingInput(ctx context.Context, owner, run string) (*HumanInput, error) {
	d, err := s.decision(ctx, run)
	if err != nil {
		return nil, err
	}
	if d.owner != owner {
		return nil, ErrNotFound
	}
	if d.answered != nil {
		return nil, ErrConflict
	}
	return &HumanInput{d.id, d.expires, d.body.Form.Question, d.body.Form.Options}, nil
}

// WaitForInput reuses the active execution as the natural request identity.
// It returns true only for the already committed decision of this execution.
func (s *PostgresTxStore) WaitForInput(ctx context.Context, run, id, claim string, deadline time.Time, c InputCipher) (bool, error) {
	stage, err := s.LockStageOperation(ctx, run, id, claim)
	if err != nil {
		return false, err
	}
	spec, err := resolved.DecodeResolvedStageSnapshot(stage.StageSpecSnapshot)
	if err != nil || stage.State != StageRunning || spec.Operation == nil || spec.Operation.Ref != contracts.HumanInputOperation || deadline.IsZero() {
		return false, ErrInvalid
	}
	form, err := resolved.InputForm(spec.Operation.Arguments)
	if err != nil {
		return false, ErrInvalid
	}
	if c == nil || c.KeyID() == "" {
		return false, ErrInputUnavailable
	}
	parent, err := s.GetRun(ctx, run)
	if err != nil {
		return false, err
	}
	if h := parent.WorkerCheckpoint; h != nil {
		if h.Phase != "waiting" || h.Holder != id {
			return false, ErrInvalid
		}
		_, snapshot, err := s.WithInputCipher(c).openCheckpoint(ctx, run, *h)
		if err != nil {
			return false, err
		}
		form.Question = snapshot.Question
		if form.Validate() != nil {
			return false, ErrInvalid
		}
		if original := time.UnixMicro(h.DeadlineUS); original.Before(deadline) {
			deadline = original
		}
	} else {
		workflow, err := resolved.DecodeResolvedWorkflowSnapshot(parent.WorkflowSnapshot)
		if err != nil || workflow.Stages[workflow.EntryStage].CanAskHuman() {
			return false, ErrInvalid
		}
	}
	return s.openQuestion(ctx, run, id, claim, deadline, c, form)
}

func (s *PostgresTxStore) openQuestion(ctx context.Context, run, id, claim string, deadline time.Time, c InputCipher, form resolved.HumanInputForm) (bool, error) {
	var err error
	var previous *string
	d := decision{run: run, id: id, key: c.KeyID(), body: inputBody{Form: form}}
	if err = s.tx.QueryRow(ctx, `SELECT owner_id,input_stage_id FROM workflow_runs WHERE run_id=$1`, run).Scan(&d.owner, &previous); err != nil {
		return false, err
	}
	if previous != nil && *previous == id {
		old, err := s.WithInputCipher(c).decision(ctx, run)
		if err != nil {
			return false, err
		}
		if old.body.Form.Question != form.Question || old.body.Form.TimeoutSeconds != form.TimeoutSeconds || !slices.Equal(old.body.Form.Options, form.Options) {
			return false, ErrInvalid
		}
		return old.answered != nil, nil
	}
	if err := pg.LockAdvisory(ctx, s.tx, pg.NewAdvisoryKey("run-input-capacity")); err != nil {
		return false, err
	}
	var available bool
	if err := s.tx.QueryRow(ctx, inputCapacitySQL, d.owner).Scan(&available); err != nil {
		return false, err
	}
	if !available {
		return false, ErrInputCapacity
	}
	// Waiting for the capacity lock still spends active time.
	if err := s.tx.QueryRow(ctx, inputClockSQL, form.TimeoutSeconds, deadline).Scan(&d.expires, &d.remaining); err != nil {
		return false, err
	}
	if d.remaining <= 0 {
		return false, context.DeadlineExceeded
	}
	sealed, err := d.seal(c)
	if err != nil {
		return false, err
	}
	tag, err := s.tx.Exec(ctx, `UPDATE workflow_runs SET input_stage_id=$2,input_key_id=$3,input_body=$4,
 input_expires_at=$5,input_remaining_us=$6,input_answered_at=NULL,input_active_until=NULL,updated_at=clock_timestamp()
 WHERE run_id=$1 AND NOT awaiting_input AND scheduler_claim_id=$7 AND scheduler_claim_expires_at>clock_timestamp()`,
		run, id, d.key, sealed, d.expires, d.remaining, claim)
	if err != nil {
		return false, err
	}
	if tag.RowsAffected() != 1 {
		return false, ErrConflict
	}
	return false, nil
}

func (s *PostgresStore) AnswerHumanInput(ctx context.Context, owner, run, key string, reply InputReply) (InputAcceptance, error) {
	var result InputAcceptance
	if !contracts.ValidIdempotencyKey(key) || !contracts.ValidResourceID(reply.RequestID) || !contracts.ValidName(reply.Choice) || len(reply.Choice) > 64 {
		return result, ErrInvalid
	}
	err := pg.Within(ctx, s.db, pgx.TxOptions{}, func(tx pgx.Tx) error {
		result = InputAcceptance{}
		var current *string
		err := tx.QueryRow(ctx, `SELECT input_stage_id FROM workflow_runs WHERE run_id=$1 AND owner_id=$2 FOR UPDATE`, run, owner).Scan(&current)
		if errors.Is(err, pgx.ErrNoRows) {
			return ErrNotFound
		}
		if err != nil {
			return err
		}
		if s.inputCipher == nil || s.inputCipher.KeyID() == "" {
			return ErrInputUnavailable
		}
		b, _ := json.Marshal([]string{owner, run, reply.RequestID, reply.Choice})
		defer clear(b)
		receipt, replayed, err := pg.KeyedMutation(ctx, tx, pg.HumanInputReceiptKey(owner, run, key), s.inputCipher.InputDigest(b), func() (pg.Receipt, error) {
			if current == nil || *current != reply.RequestID {
				return pg.Receipt{}, ErrConflict
			}
			store := NewPostgresStore(tx, s.storage).WithInputCipher(s.inputCipher)
			d, err := store.decision(ctx, run)
			if err != nil {
				return pg.Receipt{}, err
			}
			if d.answered != nil {
				return pg.Receipt{}, ErrConflict
			}
			if !slices.Contains(d.body.Form.Options, reply.Choice) {
				return pg.Receipt{}, ErrInvalid
			}
			d.body.Choice = reply.Choice
			d.answered = &result.AcceptedAt
			sealed, err := d.seal(s.inputCipher)
			if err != nil {
				return pg.Receipt{}, err
			}
			result.RequestID = d.id
			err = tx.QueryRow(ctx, `WITH instant AS MATERIALIZED (SELECT clock_timestamp() AS t)
    UPDATE workflow_runs SET input_body=$3,input_answered_at=t,updated_at=t FROM instant
    WHERE run_id=$1 AND input_stage_id=$2 AND awaiting_input AND state='running' AND input_expires_at>t
    RETURNING input_answered_at`, run, d.id, sealed).Scan(&result.AcceptedAt)
			if errors.Is(err, pgx.ErrNoRows) {
				return pg.Receipt{}, ErrConflict
			}
			if err != nil {
				return pg.Receipt{}, err
			}
			response, err := json.Marshal(result)
			return pg.Receipt{OwnerID: owner, ResourceID: run, Operation: "input.answer", Response: response}, err
		})
		if errors.Is(err, pg.ErrReceiptMismatch) {
			return contracts.ErrIdempotencyConflict
		}
		if err != nil {
			return err
		}
		if strictjson.DecodeNonNull(receipt.Response, &result) != nil || result.RequestID != reply.RequestID || result.AcceptedAt.IsZero() {
			return fmt.Errorf("invalid input receipt")
		}
		result.Replayed = replayed
		return nil
	})
	return result, err
}

// InputForConsumer runs inside the existing operation fence.
func (s *PostgresStore) InputForConsumer(ctx context.Context, run, target, source string) (string, error) {
	var ok bool
	if err := s.db.QueryRow(ctx, inputConsumerSQL, run, target, source).Scan(&ok); err != nil {
		return "", err
	}
	if !ok {
		return "", ErrInvalid
	}
	d, err := s.decision(ctx, run)
	if err != nil {
		return "", err
	}
	return d.body.Choice, nil
}
