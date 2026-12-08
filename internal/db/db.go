// Package db manages SQLite connectivity, embedded schema migrations, vector
// serialization, and shared domain models for Local AI Media Organizer.
package db

import (
	"context"
	"crypto/rand"
	"database/sql"
	"embed"
	"encoding/binary"
	"errors"
	"fmt"
	"io/fs"
	"math"
	"net/url"
	"os"
	"path/filepath"
	"sort"
	"strconv"
	"strings"
	"time"

	_ "modernc.org/sqlite"
)

//go:embed migrations/*.sql
var migrationsFS embed.FS

// ErrNotFound is returned when a requested record does not exist.
var ErrNotFound = errors.New("db: record not found")

// Store owns the underlying SQLite connection pool and migration lifecycle.
type Store struct {
	db *sql.DB
}

// Open opens (or creates) a file-backed SQLite database at path, configures
// WAL mode and foreign key enforcement, and runs any pending migrations.
func Open(path string) (*Store, error) {
	if path == "" {
		return nil, errors.New("db: path must not be empty")
	}
	if dir := filepath.Dir(path); dir != "" && dir != "." {
		if err := os.MkdirAll(dir, 0o755); err != nil {
			return nil, fmt.Errorf("db: create directory: %w", err)
		}
	}

	sqlDB, err := sql.Open("sqlite", buildFileDSN(path))
	if err != nil {
		return nil, fmt.Errorf("db: open sqlite: %w", err)
	}
	// SQLite allows one writer at a time; capping the pool to 1 connection prevents
	// SQLITE_BUSY contention across concurrent Wails UI and background goroutines.
	sqlDB.SetMaxOpenConns(1)

	store := &Store{db: sqlDB}
	if err := store.init(context.Background(), false); err != nil {
		_ = sqlDB.Close()
		return nil, err
	}
	return store, nil
}

// OpenMemory opens a uniquely named in-memory SQLite database for isolated unit tests.
func OpenMemory() (*Store, error) {
	// Each call gets a distinct memory DB name so parallel tests stay isolated.
	dsn := fmt.Sprintf("file:memdb_%s?mode=memory&cache=shared&_pragma=foreign_keys(1)&_pragma=busy_timeout(5000)", NewID())
	sqlDB, err := sql.Open("sqlite", dsn)
	if err != nil {
		return nil, fmt.Errorf("db: open memory sqlite: %w", err)
	}
	sqlDB.SetMaxOpenConns(1)

	store := &Store{db: sqlDB}
	if err := store.init(context.Background(), true); err != nil {
		_ = sqlDB.Close()
		return nil, err
	}
	return store, nil
}

// buildFileDSN constructs a cross-platform SQLite file URI with connection pragmas.
func buildFileDSN(path string) string {
	abs, err := filepath.Abs(path)
	if err != nil {
		abs = path
	}
	slashed := filepath.ToSlash(abs)

	q := url.Values{}
	q.Add("_pragma", "foreign_keys(1)")
	q.Add("_pragma", "journal_mode(WAL)")
	q.Add("_pragma", "synchronous(NORMAL)")
	q.Add("_pragma", "busy_timeout(5000)")

	var fileURI string
	if strings.HasPrefix(slashed, "//") {
		// Windows UNC paths (//server/share/dir) map to file://server/share/dir.
		trimmed := strings.TrimPrefix(slashed, "//")
		fileURI = "file://" + (&url.URL{Path: "/" + trimmed}).EscapedPath()[1:]
	} else {
		// Windows drive paths (C:/...) must have a leading slash so SQLite's URI
		// parser does not treat the drive letter 'C:' as an invalid URI authority.
		if !strings.HasPrefix(slashed, "/") {
			slashed = "/" + slashed
		}
		fileURI = "file://" + (&url.URL{Path: slashed}).EscapedPath()
	}
	return fileURI + "?" + q.Encode()
}

func (s *Store) init(ctx context.Context, isMemory bool) error {
	pragmas := []string{
		"PRAGMA foreign_keys = ON;",
		"PRAGMA busy_timeout = 5000;",
	}
	if !isMemory {
		pragmas = append(pragmas,
			"PRAGMA journal_mode = WAL;",
			"PRAGMA synchronous = NORMAL;",
		)
	}
	for _, p := range pragmas {
		if _, err := s.db.ExecContext(ctx, p); err != nil {
			return fmt.Errorf("db: apply %q: %w", p, err)
		}
	}
	return s.migrate(ctx)
}

// migrate runs embedded *.sql files in numeric prefix order inside transactions.
func (s *Store) migrate(ctx context.Context) error {
	if _, err := s.db.ExecContext(ctx, `
		CREATE TABLE IF NOT EXISTS schema_migrations (
			version    INTEGER PRIMARY KEY,
			applied_at TEXT NOT NULL
		);
	`); err != nil {
		return fmt.Errorf("db: ensure schema_migrations: %w", err)
	}

	entries, err := fs.ReadDir(migrationsFS, "migrations")
	if err != nil {
		return fmt.Errorf("db: read migrations dir: %w", err)
	}

	type migration struct {
		version int
		name    string
	}
	var list []migration
	for _, e := range entries {
		if e.IsDir() || !strings.HasSuffix(e.Name(), ".sql") {
			continue
		}
		prefix, _, ok := strings.Cut(e.Name(), "_")
		if !ok {
			return fmt.Errorf("db: invalid migration filename %q", e.Name())
		}
		ver, err := strconv.Atoi(prefix)
		if err != nil {
			return fmt.Errorf("db: parse migration version %q: %w", e.Name(), err)
		}
		list = append(list, migration{version: ver, name: e.Name()})
	}
	sort.Slice(list, func(i, j int) bool { return list[i].version < list[j].version })

	for _, m := range list {
		var exists int
		err := s.db.QueryRowContext(ctx, `SELECT COUNT(*) FROM schema_migrations WHERE version = ?`, m.version).Scan(&exists)
		if err != nil {
			return fmt.Errorf("db: check migration %d: %w", m.version, err)
		}
		if exists > 0 {
			continue
		}

		sqlBytes, err := migrationsFS.ReadFile("migrations/" + m.name)
		if err != nil {
			return fmt.Errorf("db: read migration %s: %w", m.name, err)
		}

		if err := s.WithTx(ctx, func(tx *sql.Tx) error {
			if _, err := tx.ExecContext(ctx, string(sqlBytes)); err != nil {
				return fmt.Errorf("db: exec migration %s: %w", m.name, err)
			}
			_, err := tx.ExecContext(ctx, `INSERT INTO schema_migrations (version, applied_at) VALUES (?, ?)`,
				m.version, time.Now().UTC().Format(time.RFC3339Nano))
			return err
		}); err != nil {
			return err
		}
	}
	return nil
}

// Close closes the underlying SQLite connection.
func (s *Store) Close() error {
	if s == nil || s.db == nil {
		return nil
	}
	return s.db.Close()
}

// SQL returns the underlying *sql.DB handle for repositories and diagnostics.
func (s *Store) SQL() *sql.DB {
	return s.db
}

// WithTx executes fn inside a SQLite transaction, rolling back on error or panic.
func (s *Store) WithTx(ctx context.Context, fn func(*sql.Tx) error) error {
	tx, err := s.db.BeginTx(ctx, nil)
	if err != nil {
		return fmt.Errorf("db: begin tx: %w", err)
	}
	defer func() {
		if p := recover(); p != nil {
			_ = tx.Rollback()
			panic(p)
		}
	}()
	if err := fn(tx); err != nil {
		_ = tx.Rollback()
		return err
	}
	if err := tx.Commit(); err != nil {
		return fmt.Errorf("db: commit tx: %w", err)
	}
	return nil
}

// EncodeVector serializes a float32 embedding slice into compact little-endian bytes.
func EncodeVector(vec []float32) []byte {
	if len(vec) == 0 {
		return nil
	}
	buf := make([]byte, len(vec)*4)
	for i, v := range vec {
		binary.LittleEndian.PutUint32(buf[i*4:], math.Float32bits(v))
	}
	return buf
}

// DecodeVector deserializes a little-endian float32 BLOB back into a float32 slice.
func DecodeVector(data []byte) ([]float32, error) {
	if len(data) == 0 {
		return nil, nil
	}
	if len(data)%4 != 0 {
		return nil, fmt.Errorf("db: invalid vector blob length %d", len(data))
	}
	vec := make([]float32, len(data)/4)
	for i := range vec {
		vec[i] = math.Float32frombits(binary.LittleEndian.Uint32(data[i*4:]))
	}
	return vec, nil
}

// NewID generates a random RFC 4122 UUIDv4 string for primary keys.
func NewID() string {
	var b [16]byte
	if _, err := rand.Read(b[:]); err != nil {
		return fmt.Sprintf("%d", time.Now().UnixNano())
	}
	b[6] = (b[6] & 0x0f) | 0x40
	b[8] = (b[8] & 0x3f) | 0x80
	return fmt.Sprintf("%08x-%04x-%04x-%04x-%012x", b[0:4], b[4:6], b[6:8], b[8:10], b[10:16])
}
