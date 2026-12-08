package classifier_test

import (
	"context"
	"math"
	"testing"
	"time"

	"github.com/AutoAsteroid/ai-media-organizer/internal/classifier"
	"github.com/AutoAsteroid/ai-media-organizer/internal/db"
	"github.com/AutoAsteroid/ai-media-organizer/internal/db/repo"
)

func TestScoreFolderWeightNormalization(t *testing.T) {
	v := []float32{1, 0, 0}

	// Mode A: text_vector only -> weight normalizes to 1.0 even when w_text=0.5.
	modeA := db.Folder{TextVector: []float32{0.8, 0.6, 0}}
	scA, ok := classifier.ScoreFolder(v, modeA, 0.7, 0.3)
	if !ok || math.Abs(scA-0.8) > 1e-6 {
		t.Fatalf("expected Mode A score 0.8, got %v ok=%v", scA, ok)
	}

	// Mode B: image_centroid only -> weight normalizes to 1.0.
	modeB := db.Folder{ImageCentroid: []float32{0.6, 0.8, 0}}
	scB, ok := classifier.ScoreFolder(v, modeB, 0.2, 0.8)
	if !ok || math.Abs(scB-0.6) > 1e-6 {
		t.Fatalf("expected Mode B score 0.6, got %v ok=%v", scB, ok)
	}

	// Blended: 0.75 * 0.6 + 0.25 * 0.8 = 0.65.
	blended := db.Folder{
		ImageCentroid: []float32{0.6, 0.8, 0},
		TextVector:    []float32{0.8, 0.6, 0},
	}
	scBlend, ok := classifier.ScoreFolder(v, blended, 0.75, 0.25)
	if !ok || math.Abs(scBlend-0.65) > 1e-6 {
		t.Fatalf("expected blended score 0.65, got %v ok=%v", scBlend, ok)
	}

	// Neither vector -> unscorable.
	if _, ok := classifier.ScoreFolder(v, db.Folder{}, 0.5, 0.5); ok {
		t.Fatal("expected folder without vectors to be unscorable")
	}
}

func TestHierarchicalRoutingAndLiveModeBCentroidUpdates(t *testing.T) {
	ctx := context.Background()
	store, err := db.OpenMemory()
	if err != nil {
		t.Fatalf("OpenMemory: %v", err)
	}
	defer store.Close()
	r := repo.New(store)

	ws, err := r.CreateWorkspace(ctx, repo.DefaultWorkspace("SortTest", []string{"/src"}, "/dst"))
	if err != nil {
		t.Fatal(err)
	}

	// Hierarchy:
	//   Travel (text: {1,0,0})
	//     ├── Beach (text: {0.9, 0.43589, 0})
	//     └── City  (text: {0.9, -0.43589, 0})
	//   Pets   (text: {0,1,0})
	//   Docs   (rule-only for .pdf)
	travel, err := r.CreateFolder(ctx, db.Folder{
		WorkspaceID: ws.ID, Name: "Travel", TextVector: []float32{1, 0, 0},
	})
	if err != nil {
		t.Fatal(err)
	}
	beach, err := r.CreateFolder(ctx, db.Folder{
		WorkspaceID: ws.ID, ParentID: &travel.ID, Name: "Beach", TextVector: []float32{0.9, 0.43589, 0},
	})
	if err != nil {
		t.Fatal(err)
	}
	_, err = r.CreateFolder(ctx, db.Folder{
		WorkspaceID: ws.ID, ParentID: &travel.ID, Name: "City", TextVector: []float32{0.9, -0.43589, 0},
	})
	if err != nil {
		t.Fatal(err)
	}
	pets, err := r.CreateFolder(ctx, db.Folder{
		WorkspaceID: ws.ID, Name: "Pets", TextVector: []float32{0, 1, 0},
	})
	if err != nil {
		t.Fatal(err)
	}
	docsFolder, err := r.CreateFolder(ctx, db.Folder{
		WorkspaceID: ws.ID, Name: "Docs",
	})
	if err != nil {
		t.Fatal(err)
	}
	if _, err := r.CreateRule(ctx, db.FolderRule{
		FolderID:         docsFolder.ID,
		WorkspaceID:      ws.ID,
		Priority:         10,
		Enabled:          true,
		Extensions:       []string{".pdf"},
		DateSubfolderFmt: "YYYY/MM",
	}); err != nil {
		t.Fatal(err)
	}

	// Empty folder for Mode B live seeding (starts with no text_vector or image_centroid).
	food, err := r.CreateFolder(ctx, db.Folder{
		WorkspaceID: ws.ID, Name: "Food",
	})
	if err != nil {
		t.Fatal(err)
	}

	exifAt := time.Date(2026, 3, 14, 9, 0, 0, 0, time.UTC)
	if err := r.UpsertMediaItems(ctx, []db.MediaItem{
		{ID: "beach1", WorkspaceID: ws.ID, SourcePath: "/src/beach.jpg", Filename: "beach.jpg", Extension: ".jpg", MediaType: db.MediaTypeImage, SizeBytes: 100, XXHash64: "1", FileModifiedAt: exifAt},
		{ID: "tie_sub", WorkspaceID: ws.ID, SourcePath: "/src/travel_tie.jpg", Filename: "travel_tie.jpg", Extension: ".jpg", MediaType: db.MediaTypeImage, SizeBytes: 100, XXHash64: "2", FileModifiedAt: exifAt},
		{ID: "tie_root", WorkspaceID: ws.ID, SourcePath: "/src/ambig.jpg", Filename: "ambig.jpg", Extension: ".jpg", MediaType: db.MediaTypeImage, SizeBytes: 100, XXHash64: "3", FileModifiedAt: exifAt},
		{ID: "food_seed", WorkspaceID: ws.ID, SourcePath: "/src/pasta.jpg", Filename: "pasta.jpg", Extension: ".jpg", MediaType: db.MediaTypeImage, SizeBytes: 100, XXHash64: "4", FileModifiedAt: exifAt},
		{ID: "food_other", WorkspaceID: ws.ID, SourcePath: "/src/pizza.jpg", Filename: "pizza.jpg", Extension: ".jpg", MediaType: db.MediaTypeImage, SizeBytes: 100, XXHash64: "5", FileModifiedAt: exifAt},
		{ID: "doc1", WorkspaceID: ws.ID, SourcePath: "/src/tax.pdf", Filename: "tax.pdf", Extension: ".pdf", MediaType: db.MediaTypeDocument, SizeBytes: 100, XXHash64: "6", ExifTakenAt: &exifAt, FileModifiedAt: exifAt},
		{ID: "doc_unmatched", WorkspaceID: ws.ID, SourcePath: "/src/readme.txt", Filename: "readme.txt", Extension: ".txt", MediaType: db.MediaTypeDocument, SizeBytes: 100, XXHash64: "7", FileModifiedAt: exifAt},
	}); err != nil {
		t.Fatal(err)
	}

	if err := r.UpsertMediaEmbeddings(ctx, []db.MediaEmbedding{
		// Strong match for Travel -> Beach
		{MediaID: "beach1", ModelName: "ViT-B-32", Vector: []float32{0.9, 0.43589, 0}},
		// Strong match for Travel ({1,0,0}), exact tie between Beach and City (y=0) -> must stay in Travel!
		{MediaID: "tie_sub", ModelName: "ViT-B-32", Vector: []float32{1, 0, 0}},
		// Equal cosine to Travel and Pets -> root tie -> Review!
		{MediaID: "tie_root", ModelName: "ViT-B-32", Vector: []float32{0.7071, 0.7071, 0}},
		// Orthogonal to Travel and Pets -> z-axis -> initially Review, then Food after Mode B seed!
		{MediaID: "food_seed", ModelName: "ViT-B-32", Vector: []float32{0, 0, 1}},
		{MediaID: "food_other", ModelName: "ViT-B-32", Vector: []float32{0, 0, 1}},
		// Even if a doc somehow had a vector, rules-only enforcement routes unmatched docs to Review.
		{MediaID: "doc_unmatched", ModelName: "ViT-B-32", Vector: []float32{0, 1, 0}},
	}); err != nil {
		t.Fatal(err)
	}
	_ = pets

	sess, err := classifier.NewSession(ctx, r, ws)
	if err != nil {
		t.Fatalf("NewSession: %v", err)
	}

	opts := classifier.ClassifyOptions{
		WImg:          0.5,
		WText:         0.5,
		MinConfidence: 0.5,
		MinMargin:     0.1,
		MaxDepth:      4,
	}
	res, err := sess.ClassifyAll(ctx, opts)
	if err != nil {
		t.Fatalf("ClassifyAll: %v", err)
	}
	if res.TotalItems != 7 {
		t.Fatalf("expected 7 total items, got %d", res.TotalItems)
	}

	byID := make(map[string]db.Assignment)
	for _, a := range res.Assignments {
		byID[a.MediaID] = a
	}

	if *byID["beach1"].FolderID != beach.ID || byID["beach1"].ProposedRelPath != "Travel/Beach/beach.jpg" {
		t.Fatalf("expected beach1 -> Travel/Beach, got %+v", byID["beach1"])
	}
	if *byID["tie_sub"].FolderID != travel.ID || byID["tie_sub"].Source != db.SourceAI {
		t.Fatalf("expected subfolder tie to stop at parent Travel, got %+v", byID["tie_sub"])
	}
	if byID["tie_root"].Source != db.SourceReview {
		t.Fatalf("expected root tie to route to Review, got %+v", byID["tie_root"])
	}
	if *byID["doc1"].FolderID != docsFolder.ID || byID["doc1"].Source != db.SourceRule || byID["doc1"].ProposedRelPath != "Docs/2026/03/tax.pdf" {
		t.Fatalf("expected doc1 rule match Docs/2026/03/tax.pdf, got %+v", byID["doc1"])
	}
	if byID["doc_unmatched"].Source != db.SourceReview {
		t.Fatalf("expected unmatched document to stay in Review (never AI), got %+v", byID["doc_unmatched"])
	}
	if byID["food_other"].Source != db.SourceReview {
		t.Fatalf("expected food_other initially in Review, got %+v", byID["food_other"])
	}

	// Mode B live seed feedback: user drags food_seed into Food and marks as seed.
	// Food's image_centroid updates to {0,0,1} and food_other automatically moves into Food!
	res2, err := sess.AssignManual(ctx, "food_seed", food.ID, true, opts)
	if err != nil {
		t.Fatalf("AssignManual: %v", err)
	}
	byID2 := make(map[string]db.Assignment)
	for _, a := range res2.Assignments {
		byID2[a.MediaID] = a
	}
	if *byID2["food_seed"].FolderID != food.ID || !byID2["food_seed"].IsLocked || !byID2["food_seed"].IsSeed {
		t.Fatalf("expected food_seed locked+seeded in Food, got %+v", byID2["food_seed"])
	}
	if *byID2["food_other"].FolderID != food.ID || byID2["food_other"].Source != db.SourceAI {
		t.Fatalf("expected live centroid update to route food_other into Food, got %+v", byID2["food_other"])
	}

	// Slider adjustment (MinConfidence=0.99): locked food_seed stays in Food, unlocked beach1 drops to Review.
	strictOpts := opts
	strictOpts.MinConfidence = 0.99
	res3, err := sess.ClassifyAll(ctx, strictOpts)
	if err != nil {
		t.Fatalf("ClassifyAll strict: %v", err)
	}
	byID3 := make(map[string]db.Assignment)
	for _, a := range res3.Assignments {
		byID3[a.MediaID] = a
	}
	if *byID3["food_seed"].FolderID != food.ID {
		t.Fatalf("locked food_seed must survive strict slider, got %+v", byID3["food_seed"])
	}
	if byID3["beach1"].Source != db.SourceReview {
		t.Fatalf("expected beach1 to drop to Review at MinConfidence=0.99, got %+v", byID3["beach1"])
	}
}

func TestManualDragDoesNotReclassifyOtherItems(t *testing.T) {
	ctx := context.Background()
	store, err := db.OpenMemory()
	if err != nil {
		t.Fatal(err)
	}
	defer store.Close()
	r := repo.New(store)

	ws, err := r.CreateWorkspace(ctx, repo.DefaultWorkspace("DragStability", []string{"/src"}, "/dst"))
	if err != nil {
		t.Fatal(err)
	}
	review, err := r.EnsureReviewFolder(ctx, ws.ID)
	if err != nil {
		t.Fatal(err)
	}
	family, err := r.CreateFolder(ctx, db.Folder{
		WorkspaceID:   ws.ID,
		Name:          "Family & Friends",
		Description:   "Auto-discovered category",
		ImageCentroid: []float32{1, 0, 0},
		SeedCount:     0,
	})
	if err != nil {
		t.Fatal(err)
	}
	other, err := r.CreateFolder(ctx, db.Folder{
		WorkspaceID:   ws.ID,
		Name:          "Other",
		Description:   "Auto-discovered category",
		ImageCentroid: []float32{0.98, 0.2, 0},
		SeedCount:     0,
	})
	if err != nil {
		t.Fatal(err)
	}

	now := time.Now().UTC()
	if err := r.UpsertMediaItems(ctx, []db.MediaItem{
		{ID: "i1", WorkspaceID: ws.ID, SourcePath: "/src/1.jpg", Filename: "1.jpg", Extension: ".jpg", MediaType: db.MediaTypeImage, SizeBytes: 10, XXHash64: "h1", FileModifiedAt: now},
		{ID: "i2", WorkspaceID: ws.ID, SourcePath: "/src/2.jpg", Filename: "2.jpg", Extension: ".jpg", MediaType: db.MediaTypeImage, SizeBytes: 10, XXHash64: "h2", FileModifiedAt: now},
	}); err != nil {
		t.Fatal(err)
	}
	// Vectors close enough to tie below strict margin if ClassifyAll were triggered.
	if err := r.UpsertMediaEmbeddings(ctx, []db.MediaEmbedding{
		{MediaID: "i1", ModelName: "ViT-B-32", Vector: []float32{1, 0, 0}},
		{MediaID: "i2", ModelName: "ViT-B-32", Vector: []float32{0.99, 0.1, 0}},
	}); err != nil {
		t.Fatal(err)
	}
	if err := r.UpsertAssignments(ctx, []db.Assignment{
		{MediaID: "i1", WorkspaceID: ws.ID, FolderID: &family.ID, Source: db.SourceAI, ProposedRelPath: "Family & Friends/1.jpg"},
		{MediaID: "i2", WorkspaceID: ws.ID, FolderID: &other.ID, Source: db.SourceAI, ProposedRelPath: "Other/2.jpg"},
	}, false); err != nil {
		t.Fatal(err)
	}

	// Simulate fresh session after app restart; drag i1 into Review with strict MinMargin=0.5.
	sess, err := classifier.NewSession(ctx, r, ws)
	if err != nil {
		t.Fatal(err)
	}
	opts := classifier.OptionsFromWorkspace(ws)
	opts.MinMargin = 0.5
	res, err := sess.AssignManual(ctx, "i1", review.ID, false, opts)
	if err != nil {
		t.Fatalf("AssignManual: %v", err)
	}

	byID := make(map[string]db.Assignment)
	for _, a := range res.Assignments {
		byID[a.MediaID] = a
	}
	if byID["i1"].FolderID == nil || *byID["i1"].FolderID != review.ID || byID["i1"].Source != db.SourceReview || byID["i1"].IsLocked {
		t.Fatalf("expected dragged i1 unlocked in Review, got %+v", byID["i1"])
	}
	if byID["i2"].FolderID == nil || *byID["i2"].FolderID != other.ID || byID["i2"].Source != db.SourceAI {
		t.Fatalf("expected unrelated i2 to stay in Other (never swept into Review on drag), got %+v", byID["i2"])
	}
}

func TestManualAssignmentsGuideMethod2Classification(t *testing.T) {
	ctx := context.Background()
	store, err := db.OpenMemory()
	if err != nil {
		t.Fatal(err)
	}
	defer store.Close()
	r := repo.New(store)

	ws, err := r.CreateWorkspace(ctx, repo.DefaultWorkspace("ManualGuide", []string{"/src"}, "/dst"))
	if err != nil {
		t.Fatal(err)
	}
	if _, err := r.EnsureReviewFolder(ctx, ws.ID); err != nil {
		t.Fatal(err)
	}
	pets, err := r.CreateFolder(ctx, db.Folder{WorkspaceID: ws.ID, Name: "Pets"})
	if err != nil {
		t.Fatal(err)
	}
	food, err := r.CreateFolder(ctx, db.Folder{WorkspaceID: ws.ID, Name: "Food"})
	if err != nil {
		t.Fatal(err)
	}

	now := time.Now().UTC()
	if err := r.UpsertMediaItems(ctx, []db.MediaItem{
		{ID: "dog1", WorkspaceID: ws.ID, SourcePath: "/src/dog1.jpg", Filename: "dog1.jpg", Extension: ".jpg", MediaType: db.MediaTypeImage, SizeBytes: 10, XXHash64: "d1", FileModifiedAt: now},
		{ID: "dog2", WorkspaceID: ws.ID, SourcePath: "/src/dog2.jpg", Filename: "dog2.jpg", Extension: ".jpg", MediaType: db.MediaTypeImage, SizeBytes: 10, XXHash64: "d2", FileModifiedAt: now},
		{ID: "food1", WorkspaceID: ws.ID, SourcePath: "/src/food1.jpg", Filename: "food1.jpg", Extension: ".jpg", MediaType: db.MediaTypeImage, SizeBytes: 10, XXHash64: "f1", FileModifiedAt: now},
	}); err != nil {
		t.Fatal(err)
	}
	if err := r.UpsertMediaEmbeddings(ctx, []db.MediaEmbedding{
		{MediaID: "dog1", ModelName: "ViT-B-32", Vector: []float32{1, 0, 0}},
		{MediaID: "dog2", ModelName: "ViT-B-32", Vector: []float32{0.98, 0.02, 0}},
		{MediaID: "food1", ModelName: "ViT-B-32", Vector: []float32{0, 1, 0}},
	}); err != nil {
		t.Fatal(err)
	}

	sess, err := classifier.NewSession(ctx, r, ws)
	if err != nil {
		t.Fatal(err)
	}
	opts := classifier.OptionsFromWorkspace(ws)

	// Assign dog1 and food1 manually (markAsSeed=false, as done from universal multi-select).
	if _, err := sess.AssignManual(ctx, "dog1", pets.ID, false, opts); err != nil {
		t.Fatal(err)
	}
	if _, err := sess.AssignManual(ctx, "food1", food.ID, false, opts); err != nil {
		t.Fatal(err)
	}

	// Running Method 2 classification must automatically use all manual items as guide centroids.
	res, err := sess.ClassifyAll(ctx, opts)
	if err != nil {
		t.Fatalf("ClassifyAll: %v", err)
	}
	byID := make(map[string]db.Assignment)
	for _, a := range res.Assignments {
		byID[a.MediaID] = a
	}
	if byID["dog2"].FolderID == nil || *byID["dog2"].FolderID != pets.ID || byID["dog2"].Source != db.SourceAI {
		t.Fatalf("expected dog2 to match Pets via manual centroid guide, got %+v", byID["dog2"])
	}
	gotPets, err := r.GetFolder(ctx, pets.ID)
	if err != nil {
		t.Fatal(err)
	}
	if gotPets.SeedCount != 1 || len(gotPets.ImageCentroid) != 3 {
		t.Fatalf("expected Pets centroid populated from manual item, got SeedCount=%d len=%d", gotPets.SeedCount, len(gotPets.ImageCentroid))
	}
}
