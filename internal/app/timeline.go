package app

import (
	"fmt"
	"math"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"time"

	"github.com/AutoAsteroid/ai-media-organizer/internal/ai"
	"github.com/AutoAsteroid/ai-media-organizer/internal/db"
	"github.com/rwcarlsen/goexif/exif"
)

type cachedTimelineGPS struct {
	fingerprint string
	latitude    *float64
	longitude   *float64
}

var tripPrompts = []string{
	"Golden Gate Bridge in San Francisco", "Eiffel Tower in Paris", "Statue of Liberty in New York", "Colosseum in Rome", "Taj Mahal in Agra", "Grand Canyon National Park", "Yosemite National Park", "Disneyland theme park", "Niagara Falls", "Mount Fuji in Japan",
	"Beach and ocean vacation", "Mountain hiking and nature", "City sightseeing and architecture", "Family and friends gathering", "Restaurant dining and food", "Concert and live music", "Nightlife and dancing", "Sports game and stadium", "Camping and outdoors", "Pets and animals", "Museum and art gallery", "Historic monument and ruins", "Snow skiing and winter sports", "Road trip and scenic drive", "Wedding celebration", "Birthday party", "Garden and flowers", "Farm and countryside", "Documents and screenshots",
}

// BuildTimelineClusters deterministically groups dated media by time gap; undated media is kept separate.
func BuildTimelineClusters(items []TimelineItemDTO, gap time.Duration) [][]TimelineItemDTO {
	if gap <= 0 {
		gap = 8 * time.Hour
	}
	copyItems := append([]TimelineItemDTO(nil), items...)
	sort.SliceStable(copyItems, func(i, j int) bool { return copyItems[i].DateISO < copyItems[j].DateISO })
	var groups [][]TimelineItemDTO
	var dated []TimelineItemDTO
	var undated []TimelineItemDTO
	for _, it := range copyItems {
		if !it.ReliableDate {
			undated = append(undated, it)
		} else {
			dated = append(dated, it)
		}
	}
	var group []TimelineItemDTO
	var prev time.Time
	for _, it := range dated {
		t, err := time.Parse(time.RFC3339, it.DateISO)
		if err != nil {
			undated = append(undated, it)
			continue
		}
		if len(group) > 0 && (t.Sub(prev) > gap || timelineGPSDistance(group[len(group)-1], it) > 50) {
			groups = append(groups, group)
			group = nil
		}
		group = append(group, it)
		prev = t
	}
	if len(group) > 0 {
		groups = append(groups, group)
	}
	if len(undated) > 0 {
		groups = append(groups, undated)
	}
	return groups
}

func filterTimelineItems(items []TimelineItemDTO, includeResolved bool) []TimelineItemDTO {
	if includeResolved {
		return items
	}
	out := make([]TimelineItemDTO, 0, len(items))
	for _, item := range items {
		if !item.Triaged {
			out = append(out, item)
		}
	}
	return out
}

func timelineGPSDistance(a, b TimelineItemDTO) float64 {
	if a.Latitude == nil || a.Longitude == nil || b.Latitude == nil || b.Longitude == nil {
		return 0
	}
	const earth = 6371.0
	rad := math.Pi / 180
	dLat := (*b.Latitude - *a.Latitude) * rad
	dLon := (*b.Longitude - *a.Longitude) * rad
	x := math.Sin(dLat/2)*math.Sin(dLat/2) + math.Cos(*a.Latitude*rad)*math.Cos(*b.Latitude*rad)*math.Sin(dLon/2)*math.Sin(dLon/2)
	return earth * 2 * math.Atan2(math.Sqrt(x), math.Sqrt(1-x))
}

func (s *Service) GetTimeline(workspaceID string, gapHours int, includeResolved bool) ([]TimelineClusterDTO, error) {
	ctx := s.bgCtx()
	if gapHours != 4 && gapHours != 8 && gapHours != 24 {
		gapHours = 8
	}
	if _, err := s.repo.GetWorkspace(ctx, workspaceID); err != nil {
		return nil, err
	}
	falseValue := false
	items, err := s.repo.ListMediaItems(ctx, db.MediaFilter{WorkspaceID: workspaceID, Status: db.MediaStatusActive, IsDestinationExisting: &falseValue})
	if err != nil {
		return nil, err
	}
	assigns, err := s.repo.ListAssignments(ctx, db.AssignmentFilter{WorkspaceID: workspaceID})
	if err != nil {
		return nil, err
	}
	folders, err := s.repo.ListFolders(ctx, workspaceID)
	if err != nil {
		return nil, err
	}
	folderByID := make(map[string]db.Folder, len(folders))
	for _, folder := range folders {
		folderByID[folder.ID] = folder
	}
	assigned := map[string]bool{}
	triaged := map[string]bool{}
	for _, a := range assigns {
		if a.FolderID != nil {
			if f, ok := folderByID[*a.FolderID]; ok {
				if !f.IsSystem {
					assigned[a.MediaID] = true
				}
				if f.Name == "Quarantined" || f.Name == "Skipped" {
					triaged[a.MediaID] = true
				}
			}
		}
	}
	if includeResolved {
		q, qe := s.repo.ListMediaItems(ctx, db.MediaFilter{WorkspaceID: workspaceID, Status: db.MediaStatusQuarantined})
		if qe != nil {
			return nil, qe
		}
		items = append(items, q...)
	}
	embs, err := s.repo.ListWorkspaceEmbeddings(ctx, workspaceID)
	if err != nil {
		return nil, err
	}
	vectors := map[string][]float32{}
	for _, e := range embs {
		vectors[e.MediaID] = e.Vector
	}
	groups := make([]TimelineItemDTO, 0, len(items))
	for _, it := range items {
		isTriaged := it.SkipOnApply || triaged[it.ID] || it.Status == db.MediaStatusQuarantined
		w, h, _ := mediaDimensionsAndDate(it)
		d := ""
		reliable := it.ExifTakenAt != nil
		if reliable {
			d = it.ExifTakenAt.Format(time.RFC3339)
		} else if !it.FileModifiedAt.IsZero() {
			d = it.FileModifiedAt.Format(time.RFC3339)
		}
		x := mediaToOrganizerDTO(workspaceID, it, "", "", "", 0, 0, false, false, len(vectors[it.ID]) > 0)
		x.Width = w
		x.Height = h
		x.DateISO = d
		lat, lon := s.timelineGPS(it.ID, it.SourcePath)
		groups = append(groups, TimelineItemDTO{OrganizerItemDTO: x, Assigned: assigned[it.ID], ReliableDate: reliable, Triaged: isTriaged, Latitude: lat, Longitude: lon})
	}
	groups = filterTimelineItems(groups, includeResolved)
	parts := BuildTimelineClusters(groups, time.Duration(gapHours)*time.Hour)
	var labels [][]float32
	if s.embedder != nil {
		labels, _ = s.embedder.EmbedTexts(ctx, tripPrompts)
	}
	out := make([]TimelineClusterDTO, 0, len(parts))
	for _, part := range parts {
		dated := len(part) > 0 && part[0].ReliableDate
		var start, end time.Time
		if dated {
			start, _ = time.Parse(time.RFC3339, part[0].DateISO)
			end = start
			for _, v := range part {
				t, e := time.Parse(time.RFC3339, v.DateISO)
				if e == nil {
					if t.Before(start) {
						start = t
					}
					if t.After(end) {
						end = t
					}
				}
			}
		}
		centroid := []float32(nil)
		count := 0
		for _, v := range part {
			vec := vectors[v.MediaID]
			if len(vec) == 0 {
				continue
			}
			if centroid == nil {
				centroid = make([]float32, len(vec))
			}
			if len(vec) != len(centroid) {
				continue
			}
			for j, x := range vec {
				centroid[j] += x
			}
			count++
		}
		label := ""
		confidence := 0.0
		labelAvailable := false
		if count > 0 {
			norm := float32(0)
			for _, x := range centroid {
				norm += x * x
			}
			norm = float32(math.Sqrt(float64(norm)))
			if norm > 0 {
				for j := range centroid {
					centroid[j] /= norm
				}
			}
			if len(labels) > 0 {
				label, confidence = matchTimelineLabel(centroid, tripPrompts, labels)
				labelAvailable = label != ""
			}
		}
		place := timelineClusterPlace(part)
		title := "Undated / File-Date Fallback"
		if dated {
			title = dateSpan(start, end)
		}
		if place != "" {
			title += " · " + place
		}
		if label != "" {
			title += " · " + label
		}
		clusterID := part[0].MediaID
		var saved string
		if e := s.store.SQL().QueryRowContext(ctx, "SELECT title FROM timeline_cluster_labels WHERE workspace_id=? AND cluster_id=?", workspaceID, clusterID).Scan(&saved); e == nil && strings.TrimSpace(saved) != "" {
			title = saved
		}
		out = append(out, TimelineClusterDTO{ID: clusterID, Title: title, StartISO: start.Format(time.RFC3339), EndISO: end.Format(time.RFC3339), Undated: !dated, Items: part, Label: label, Confidence: confidence, LabelAvailable: labelAvailable, Place: place})
	}
	return out, nil
}

func (s *Service) timelineGPS(itemID, path string) (*float64, *float64) {
	fingerprint := filepath.Clean(path) + "|missing"
	if info, err := os.Stat(path); err == nil {
		fingerprint = fmt.Sprintf("%s|%d:%d", filepath.Clean(path), info.Size(), info.ModTime().UnixNano())
	}
	s.rankingMu.Lock()
	if cached, ok := s.timelineGPSCache[itemID]; ok && cached.fingerprint == fingerprint {
		s.rankingMu.Unlock()
		return cached.latitude, cached.longitude
	}
	s.rankingMu.Unlock()
	lat, lon := readTimelineGPS(path)
	s.rankingMu.Lock()
	if s.timelineGPSCache == nil {
		s.timelineGPSCache = make(map[string]cachedTimelineGPS)
	}
	s.timelineGPSCache[itemID] = cachedTimelineGPS{fingerprint: fingerprint, latitude: lat, longitude: lon}
	s.rankingMu.Unlock()
	return lat, lon
}

func matchTimelineLabel(centroid []float32, prompts []string, vectors [][]float32) (string, float64) {
	label, best := "", 0.0
	for i, v := range vectors {
		if i >= len(prompts) || len(v) != len(centroid) {
			continue
		}
		score := ai.CosineSimilarity(centroid, v)
		if score > best {
			best, label = score, prompts[i]
		}
	}
	return label, best
}

func timelineClusterPlace(items []TimelineItemDTO) string {
	var lat, lon float64
	n := 0
	for _, item := range items {
		if item.Latitude != nil && item.Longitude != nil {
			lat += *item.Latitude
			lon += *item.Longitude
			n++
		}
	}
	if n == 0 {
		return ""
	}
	lat /= float64(n)
	lon /= float64(n)
	return fmt.Sprintf("%.4f, %.4f", lat, lon)
}

func dateSpan(a, b time.Time) string {
	if a.IsZero() {
		return "Undated"
	}
	if a.Format("2006-01-02") == b.Format("2006-01-02") {
		return a.Format("Jan 2, 2006")
	}
	if a.Year() == b.Year() {
		return a.Format("Jan 2") + "–" + b.Format("Jan 2, 2006")
	}
	return a.Format("Jan 2, 2006") + "–" + b.Format("Jan 2, 2006")
}

func readTimelineGPS(path string) (*float64, *float64) {
	f, e := os.Open(path)
	if e != nil {
		return nil, nil
	}
	defer f.Close()
	x, e := exif.Decode(f)
	if e != nil {
		return nil, nil
	}
	lat, lon, e := x.LatLong()
	if e != nil {
		return nil, nil
	}
	return &lat, &lon
}

func (s *Service) RenameTimelineCluster(workspaceID, clusterID, title string) error {
	if _, err := s.repo.GetWorkspace(s.bgCtx(), workspaceID); err != nil {
		return err
	}
	title = strings.TrimSpace(title)
	if title == "" {
		return fmt.Errorf("timeline: title cannot be empty")
	}
	_, err := s.store.SQL().ExecContext(s.bgCtx(), `INSERT INTO timeline_cluster_labels(workspace_id,cluster_id,title,updated_at) VALUES(?,?,?,?) ON CONFLICT(workspace_id,cluster_id) DO UPDATE SET title=excluded.title,updated_at=excluded.updated_at`, workspaceID, clusterID, title, time.Now().UTC().Format(time.RFC3339Nano))
	return err
}

func (s *Service) AssignTimelineCluster(workspaceID string, mediaIDs []string, folderID string, newFolderName string) (WorkspaceViewDTO, error) {
	if strings.TrimSpace(newFolderName) != "" {
		f, err := s.CreateFolder(workspaceID, "", newFolderName, "Created from a Timeline & Trips event")
		if err != nil {
			return WorkspaceViewDTO{}, err
		}
		folderID = f.ID
	}
	if folderID == "" {
		return WorkspaceViewDTO{}, fmt.Errorf("timeline: destination folder is required")
	}
	return s.AssignManualBatch(workspaceID, mediaIDs, folderID)
}
