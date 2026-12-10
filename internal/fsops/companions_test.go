package fsops

import (
	"os"
	"path/filepath"
	"reflect"
	"testing"
)

func TestCompanionIndexMatchesFindCompanionsAndReadsDirectoryOnce(t *testing.T) {
	dir := t.TempDir()
	for _, name := range []string{
		"IMG_001.JPG", "IMG_001.xmp", "IMG_001.JPG.aae", "IMG_002.png",
		"IMG_002.XMP", "IMG_002.png.aae", "unrelated.xmp", "IMG_001-folder.xmp",
	} {
		if err := os.WriteFile(filepath.Join(dir, name), []byte("x"), 0o644); err != nil {
			t.Fatal(err)
		}
	}

	reads := 0
	index := newCompanionIndex()
	index.readDir = func(path string) ([]os.DirEntry, error) {
		reads++
		return os.ReadDir(path)
	}
	for _, media := range []string{"IMG_001.JPG", "IMG_002.png", "IMG_001.JPG"} {
		path := filepath.Join(dir, media)
		got := index.FindCompanions(path, nil)
		want := FindCompanions(path, nil)
		if !reflect.DeepEqual(got, want) {
			t.Errorf("FindCompanions(%q) parity mismatch:\n got %#v\nwant %#v", media, got, want)
		}
	}
	if reads != 1 {
		t.Fatalf("expected one directory read for repeated lookups, got %d", reads)
	}
}

func TestCompanionLookupDoesNotReturnMediaFileAsItsOwnCompanion(t *testing.T) {
	dir := t.TempDir()
	for _, name := range []string{"document.json", "document.txt", "document.json.json"} {
		if err := os.WriteFile(filepath.Join(dir, name), []byte("x"), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	mediaPath := filepath.Join(dir, "document.json")
	for name, lookup := range map[string]func(string, []string) []CompanionFile{
		"cached":   newCompanionIndex().FindCompanions,
		"uncached": FindCompanions,
	} {
		got := lookup(mediaPath, []string{".json", ".txt"})
		if len(got) != 2 {
			t.Errorf("%s lookup returned %d companions, want 2: %#v", name, len(got), got)
			continue
		}
		for _, comp := range got {
			if filepath.Clean(comp.SrcPath) == filepath.Clean(mediaPath) {
				t.Errorf("%s lookup returned media file as its own companion", name)
			}
		}
	}
}
