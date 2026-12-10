package app

import (
	"net/http"
	"net/http/httptest"
	"path/filepath"
	"sync/atomic"
	"testing"

	"github.com/AutoAsteroid/ai-media-organizer/internal/db"
)

func TestSemanticVersionAndCompareVersion(t *testing.T) {
	tests := []struct {
		value string
		want  [3]uint64
		valid bool
	}{
		{value: "v1.2.3", want: [3]uint64{1, 2, 3}, valid: true},
		{value: " 2.10.0-rc.1+build.4 ", want: [3]uint64{2, 10, 0}, valid: true},
		{value: "v1.2", valid: false},
		{value: "v1.x.3", valid: false},
	}
	for _, tt := range tests {
		got, ok := semanticVersion(tt.value)
		if got != tt.want || ok != tt.valid {
			t.Errorf("semanticVersion(%q) = (%v, %v), want (%v, %v)", tt.value, got, ok, tt.want, tt.valid)
		}
	}

	if got := compareVersion([3]uint64{1, 10, 0}, [3]uint64{1, 2, 0}); got <= 0 {
		t.Errorf("compareVersion(1.10.0, 1.2.0) = %d, want positive", got)
	}
	if got := compareVersion([3]uint64{1, 2, 0}, [3]uint64{1, 2, 0}); got != 0 {
		t.Errorf("compareVersion(equal) = %d, want 0", got)
	}
	if got := compareVersion([3]uint64{1, 1, 9}, [3]uint64{1, 2, 0}); got >= 0 {
		t.Errorf("compareVersion(1.1.9, 1.2.0) = %d, want negative", got)
	}
}

func TestCheckForUpdateCachesNonForcedResult(t *testing.T) {
	var requests atomic.Int32
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		requests.Add(1)
		if got := r.Header.Get("User-Agent"); got != "ai-media-organizer" {
			t.Errorf("User-Agent = %q", got)
		}
		_, _ = w.Write([]byte(`{"tag_name":"v1.2.0","html_url":"https://example.test/release"}`))
	}))
	defer server.Close()

	svc := &Service{appVersion: "v1.1.0"}
	first, err := svc.checkForUpdate(false, server.URL, server.Client())
	if err != nil {
		t.Fatalf("first check: %v", err)
	}
	if !first.UpdateAvailable || first.AppVersion != "v1.1.0" || first.LatestVersion != "v1.2.0" {
		t.Fatalf("unexpected first result: %+v", first)
	}

	second, err := svc.checkForUpdate(false, "http://127.0.0.1:1/unreachable", server.Client())
	if err != nil {
		t.Fatalf("cached check: %v", err)
	}
	if second != first {
		t.Fatalf("cached result = %+v, want %+v", second, first)
	}
	if got := requests.Load(); got != 1 {
		t.Fatalf("request count = %d, want 1", got)
	}
}

func TestNewServiceUsesCurrentDefaultVersion(t *testing.T) {
	var requests atomic.Int32
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		requests.Add(1)
		_, _ = w.Write([]byte(`{"tag_name":"v1.0.0","html_url":"https://example.test/release"}`))
	}))
	defer server.Close()

	store, err := db.Open(filepath.Join(t.TempDir(), "app.db"))
	if err != nil {
		t.Fatalf("db.Open: %v", err)
	}
	defer store.Close()
	svc := NewService(ServiceConfig{Store: store})
	if svc.appVersion != "v1.0.0" {
		t.Fatalf("default app version = %q, want v1.0.0", svc.appVersion)
	}
	got, err := svc.checkForUpdate(false, server.URL, server.Client())
	if err != nil {
		t.Fatalf("CheckForUpdate: %v", err)
	}
	if got.AppVersion != "v1.0.0" || got.UpdateAvailable {
		t.Fatalf("unexpected result: %+v", got)
	}
	if requests.Load() != 1 {
		t.Fatalf("request count = %d, want 1", requests.Load())
	}
}

func TestCheckForUpdateFailurePreservesAppVersion(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		http.Error(w, "temporarily unavailable", http.StatusServiceUnavailable)
	}))
	defer server.Close()

	svc := &Service{appVersion: "v1.4.2"}
	got, err := svc.checkForUpdate(false, server.URL, server.Client())
	if err != nil {
		t.Fatalf("non-forced check should fail silently: %v", err)
	}
	if got.AppVersion != "v1.4.2" || got.UpdateAvailable || got.LatestVersion != "" || got.ReleaseURL != "" {
		t.Fatalf("unexpected offline result: %+v", got)
	}
	if cached, err := svc.checkForUpdate(false, "http://127.0.0.1:1/unreachable", server.Client()); err != nil || cached != got {
		t.Fatalf("cached offline result = %+v, %v; want %+v, nil", cached, err, got)
	}
}
