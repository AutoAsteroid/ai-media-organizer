package classifier

import (
	"context"
	"math"
	"strings"

	"github.com/AutoAsteroid/ai-media-organizer/internal/ai"
	"github.com/AutoAsteroid/ai-media-organizer/internal/db"
	"github.com/AutoAsteroid/ai-media-organizer/internal/db/repo"
)

// TagTaxonomyEntry pairs a filename-safe snake_case tag with its CLIP/SigLIP prompt.
type TagTaxonomyEntry struct {
	Tag    string
	Prompt string
}

// DefaultTagTaxonomy returns a 110+ visual tag taxonomy spanning landmarks, outdoor scenes,
// indoor rooms, people, social events, animals, food, screenshots, UI captures, documents,
// vehicles, and creative media. Every prompt uses "a photo of ..." phrasing for CLIP/SigLIP alignment.
func DefaultTagTaxonomy() []TagTaxonomyEntry {
	tags := []string{
		// Landmarks & Architecture
		"bridge_landmark",
		"tower_monument",
		"castle_palace",
		"church_cathedral",
		"temple_shrine",
		"museum_gallery",
		"stadium_arena",
		"airport_terminal",
		"train_station",
		"city_street",
		"downtown_skyline",
		"harbor_marina",
		"lighthouse_coast",
		"park_plaza",
		"historic_ruins",
		"modern_building",

		// Nature & Outdoor Scenes
		"sunset_sky",
		"sunrise_dawn",
		"beach_ocean",
		"lake_river",
		"waterfall_stream",
		"mountain_hike",
		"forest_woods",
		"desert_dunes",
		"canyon_cliffs",
		"flower_garden",
		"autumn_foliage",
		"winter_snow",
		"storm_clouds",
		"rainbow_sky",
		"starry_night",
		"aerial_landscape",
		"rural_farmland",
		"botanical_plant",

		// People, Portraits & Gatherings
		"portrait",
		"selfie",
		"group_selfie",
		"mirror_selfie",
		"indoor_gathering",
		"outdoor_gathering",
		"family_photo",
		"friends_hangout",
		"wedding_ceremony",
		"birthday_party",
		"concert_crowd",
		"graduation_event",
		"baby_child",
		"street_fashion",
		"business_headshot",

		// Animals & Pets
		"pet_animal",
		"dog_puppy",
		"cat_kitten",
		"bird_wildlife",
		"horse_equestrian",
		"fish_aquarium",
		"wild_animal",
		"insect_butterfly",

		// Food & Dining
		"food_meal",
		"restaurant_dining",
		"breakfast_brunch",
		"coffee_cafe",
		"dessert_pastry",
		"pizza_burger",
		"asian_cuisine",
		"salad_healthy",
		"drinks_cocktails",
		"home_cooking",
		"grocery_produce",

		// Screenshots, UI & Digital Media
		"chat_screenshot",
		"app_screenshot",
		"web_browser",
		"social_media_post",
		"code_terminal",
		"error_dialog",
		"map_navigation",
		"music_player_ui",
		"video_call_screen",
		"meme_graphic",
		"comic_illustration",
		"digital_artwork",
		"wallpaper_abstract",
		"qr_code_barcode",
		"gaming_capture",
		"spreadsheet_table",

		// Documents, Receipts & Text
		"receipt_invoice",
		"document_page",
		"handwritten_note",
		"whiteboard_notes",
		"book_magazine",
		"id_card_ticket",
		"shipping_label",
		"financial_chart",
		"presentation_slide",
		"calendar_schedule",

		// Vehicles & Transport
		"car_vehicle",
		"sports_car",
		"motorcycle_bike",
		"train_subway",
		"airplane_flight",
		"boat_ship",
		"bicycle_cycling",

		// Indoors, Workspace & Lifestyle
		"workspace_desk",
		"living_room",
		"bedroom_interior",
		"kitchen_interior",
		"bathroom_interior",
		"office_meeting",
		"gym_fitness",
		"retail_shopping",
		"workshop_garage",

		// Night, Events, Tech & Objects
		"night_city",
		"neon_signs",
		"fireworks_night",
		"holiday_decor",
		"electronics_gadget",
		"camera_gear",
		"sports_action",
		"swimming_pool",
		"camping_tent",
		"musical_instrument",
	}

	out := make([]TagTaxonomyEntry, 0, len(tags))
	for _, tag := range tags {
		phrase := strings.ReplaceAll(tag, "_", " ")
		out = append(out, TagTaxonomyEntry{
			Tag:    tag,
			Prompt: "a photo of " + phrase,
		})
	}
	return out
}

// ResolveCachedAITags assigns the highest mean-centered / z-score CLIP/SigLIP tag from
// DefaultTagTaxonomy() to each embedded workspace item using stored SQLite embeddings
// and cached taxonomy prompt vectors (zero new image inference).
func ResolveCachedAITags(
	ctx context.Context,
	r *repo.Repo,
	emb ai.Embedder,
	cache *QueryVectorCache,
	workspaceID, modelID string,
) map[string]string {
	embs, err := r.ListWorkspaceEmbeddings(ctx, workspaceID)
	if err != nil || len(embs) == 0 {
		return nil
	}
	targetModel := strings.TrimSpace(modelID)
	if targetModel == "" {
		targetModel = embs[0].ModelName
	}

	taxonomy := DefaultTagTaxonomy()
	prompts := make([]string, len(taxonomy))
	for i, entry := range taxonomy {
		prompts[i] = entry.Prompt
	}
	promptVecs := loadSuggestionTagVectors(ctx, emb, cache, targetModel, prompts)
	if len(promptVecs) == 0 {
		return nil
	}

	tagVecs := make(map[string][]float32, len(taxonomy))
	orderedTags := make([]string, 0, len(taxonomy))
	for _, entry := range taxonomy {
		if vec, ok := promptVecs[entry.Prompt]; ok && len(vec) > 0 {
			tagVecs[entry.Tag] = vec
			orderedTags = append(orderedTags, entry.Tag)
		}
	}
	return AssignMeanCenteredTags(embs, orderedTags, tagVecs, targetModel)
}

// AssignMeanCenteredTags scores each embedding against tagVecs, subtracts each tag's
// workspace-wide mean similarity (and scales by workspace-wide tag spread when >= 2 items exist)
// so broad catch-all tags do not dominate every file. Falls back to raw argmax when a single
// item exists or when all items have zero spread.
func AssignMeanCenteredTags(
	embs []db.MediaEmbedding,
	tags []string,
	tagVecs map[string][]float32,
	targetModel string,
) map[string]string {
	if len(embs) == 0 || len(tags) == 0 || len(tagVecs) == 0 {
		return nil
	}

	var compatible []db.MediaEmbedding
	for _, e := range embs {
		if len(e.Vector) == 0 {
			continue
		}
		if targetModel != "" && e.ModelName != "" && e.ModelName != targetModel {
			continue
		}
		compatible = append(compatible, e)
	}
	if len(compatible) == 0 {
		return nil
	}

	raw := make([][]float64, len(compatible))
	for i, e := range compatible {
		row := make([]float64, len(tags))
		for j, tag := range tags {
			tVec := tagVecs[tag]
			if len(tVec) != len(e.Vector) {
				row[j] = math.NaN()
				continue
			}
			sc := ai.CosineSimilarity(tVec, e.Vector)
			if math.IsNaN(sc) || math.IsInf(sc, 0) {
				row[j] = math.NaN()
				continue
			}
			row[j] = sc
		}
		raw[i] = row
	}

	means := make([]float64, len(tags))
	stds := make([]float64, len(tags))
	counts := make([]int, len(tags))
	hasSpread := false
	for j := range tags {
		var sum float64
		var cnt int
		for i := range compatible {
			if !math.IsNaN(raw[i][j]) {
				sum += raw[i][j]
				cnt++
			}
		}
		counts[j] = cnt
		if cnt == 0 {
			continue
		}
		mean := sum / float64(cnt)
		means[j] = mean

		var sqDiff float64
		for i := range compatible {
			if !math.IsNaN(raw[i][j]) {
				d := raw[i][j] - mean
				sqDiff += d * d
			}
		}
		std := math.Sqrt(sqDiff / float64(cnt))
		stds[j] = std
		if cnt >= 2 && std > 1e-4 {
			hasSpread = true
		}
	}

	out := make(map[string]string, len(compatible))
	for i, e := range compatible {
		bestTag := ""
		bestAdjusted := math.Inf(-1)
		bestRaw := 0.0

		for j, tag := range tags {
			sc := raw[i][j]
			if math.IsNaN(sc) {
				continue
			}
			if hasSpread && counts[j] >= 2 {
				if sc <= 0 {
					continue
				}
				denom := math.Max(stds[j], 0.02)
				z := (sc - means[j]) / denom
				if z > bestAdjusted || (z == bestAdjusted && sc > bestRaw) {
					bestAdjusted = z
					bestRaw = sc
					bestTag = tag
				}
			} else if sc > bestRaw {
				bestRaw = sc
				bestTag = tag
			}
		}
		if bestTag != "" {
			out[e.MediaID] = bestTag
		}
	}
	return out
}
