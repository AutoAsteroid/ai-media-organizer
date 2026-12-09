package db_test

import (
	"context"
	"errors"
	"math"
	"path/filepath"
	"testing"

	"database/sql"

	"github.com/AutoAsteroid/ai-media-organizer/internal/db"
	"github.com/AutoAsteroid/ai-media-organizer/internal/db/repo"
)

func TestOpenFileMigrationsAndPragmas(t *testing.T) {
	ctx := context.Background()
	dbPath := filepath.Join(t.TempDir(), "nested", "app.db")

	store, err := db.Open(dbPath)
	if err != nil {
		t.Fatalf("Open failed: %v", err)
	}

	var fk int
	if err := store.SQL().QueryRowContext(ctx, "PRAGMA foreign_keys;").Scan(&fk); err != nil {
		t.Fatalf("query foreign_keys: %v", err)
	}
	if fk != 1 {
		t.Fatalf("expected foreign_keys=1, got %d", fk)
	}

	var mode string
	if err := store.SQL().QueryRowContext(ctx, "PRAGMA journal_mode;").Scan(&mode); err != nil {
		t.Fatalf("query journal_mode: %v", err)
	}
	if mode != "wal" {
		t.Fatalf("expected journal_mode=wal, got %q", mode)
	}

	if err := store.Close(); err != nil {
		t.Fatalf("Close failed: %v", err)
	}

	// Re-open to verify embedded migrations are idempotent.
	store2, err := db.Open(dbPath)
	if err != nil {
		t.Fatalf("re-Open failed: %v", err)
	}
	defer store2.Close()

	var count int
	if err := store2.SQL().QueryRowContext(ctx, "SELECT COUNT(*) FROM schema_migrations").Scan(&count); err != nil {
		t.Fatalf("count schema_migrations: %v", err)
	}
	if count != 8 {
		t.Fatalf("expected 8 applied migrations, got %d", count)
	}
}

func TestWithTxRollbackAndVectorCodec(t *testing.T) {
	ctx := context.Background()
	store, err := db.OpenMemory()
	if err != nil {
		t.Fatalf("OpenMemory: %v", err)
	}
	defer store.Close()

	sentinel := errors.New("boom")
	err = store.WithTx(ctx, func(tx *sql.Tx) error {
		if _, err := tx.ExecContext(ctx, `
			INSERT INTO workspaces (id, name, source_paths_json, destination_path, created_at, updated_at)
			VALUES ('w1', 'Test', '[]', '/dst', '2026-01-01T00:00:00Z', '2026-01-01T00:00:00Z')`); err != nil {
			return err
		}
		return sentinel
	})
	if !errors.Is(err, sentinel) {
		t.Fatalf("expected sentinel error, got %v", err)
	}

	var count int
	if err := store.SQL().QueryRowContext(ctx, `SELECT COUNT(*) FROM workspaces WHERE id = 'w1'`).Scan(&count); err != nil {
		t.Fatalf("query workspaces: %v", err)
	}
	if count != 0 {
		t.Fatalf("expected rolled-back transaction, got %d rows", count)
	}

	vec := []float32{0.6, -0.8, 0.125, 0}
	decoded, err := db.DecodeVector(db.EncodeVector(vec))
	if err != nil {
		t.Fatalf("DecodeVector: %v", err)
	}
	if len(decoded) != len(vec) {
		t.Fatalf("length mismatch: got %d want %d", len(decoded), len(vec))
	}
	for i := range vec {
		if math.Abs(float64(decoded[i]-vec[i])) > 1e-6 {
			t.Fatalf("vector mismatch at %d: got %v want %v", i, decoded[i], vec[i])
		}
	}

	if _, err := db.DecodeVector([]byte{1, 2, 3}); err == nil {
		t.Fatal("expected error for non-4-byte-aligned vector blob")
	}
}

func TestLegacyDuplicatesFolderMigratesToQuarantined(t *testing.T) {
	ctx := context.Background()
	path := filepath.Join(t.TempDir(), "migration.db")
	store, err := db.Open(path)
	if err != nil {
		t.Fatal(err)
	}
	r := repo.New(store)
	ws, err := r.CreateWorkspace(ctx, repo.DefaultWorkspace("legacy", []string{"/source"}, "/destination"))
	if err != nil {
		t.Fatal(err)
	}
	legacy, err := r.CreateFolder(ctx, db.Folder{WorkspaceID: ws.ID, Name: "Duplicates", IsSystem: true})
	if err != nil {
		t.Fatal(err)
	}
	if _, err := store.SQL().ExecContext(ctx, "DELETE FROM schema_migrations WHERE version = 4"); err != nil {
		t.Fatal(err)
	}
	if err := store.Close(); err != nil {
		t.Fatal(err)
	}
	store, err = db.Open(path)
	if err != nil {
		t.Fatal(err)
	}
	defer store.Close()
	migrated, err := repo.New(store).GetFolder(ctx, legacy.ID)
	if err != nil || migrated.Name != "Quarantined" || !migrated.IsSystem {
		t.Fatalf("legacy folder did not preserve its ID and migrate: folder=%+v err=%v", migrated, err)
	}
}
