package scanner

import (
	"fmt"
	"math/bits"
	"runtime"
	"sort"
	"sync"
	"time"

	"github.com/AutoAsteroid/ai-media-organizer/internal/db"
)

// SelectKeeper picks the winning file to keep from a duplicate group using
// the configured TieBreakerCriterion priority list, falling back to
// deterministic path/ID ordering.
func SelectKeeper(candidates []db.MediaItem, priority []TieBreakerCriterion) db.MediaItem {
	if len(candidates) == 0 {
		return db.MediaItem{}
	}
	if len(priority) == 0 {
		priority = DefaultAutoKeepPriority()
	}
	best := candidates[0]
	for _, cand := range candidates[1:] {
		if compareCandidates(cand, best, priority) < 0 {
			best = cand
		}
	}
	return best
}

// compareCandidates returns < 0 if a is a better keeper than b.
func compareCandidates(a, b db.MediaItem, priority []TieBreakerCriterion) int {
	for _, crit := range priority {
		switch crit {
		case TieExistingDest:
			if a.IsDestinationExisting != b.IsDestinationExisting {
				if a.IsDestinationExisting {
					return -1
				}
				return 1
			}
		case TieHighestResolution:
			ra := resolutionPixels(a)
			rb := resolutionPixels(b)
			if ra != rb {
				if ra > rb {
					return -1
				}
				return 1
			}
		case TieLargestSize:
			if a.SizeBytes != b.SizeBytes {
				if a.SizeBytes > b.SizeBytes {
					return -1
				}
				return 1
			}
		case TieOldestDate:
			ta := effectiveTimestamp(a)
			tb := effectiveTimestamp(b)
			if !ta.Equal(tb) {
				if ta.Before(tb) {
					return -1
				}
				return 1
			}
		case TieShortestPath:
			la := len(a.SourcePath)
			lb := len(b.SourcePath)
			if la != lb {
				if la < lb {
					return -1
				}
				return 1
			}
		}
	}
	if a.SourcePath != b.SourcePath {
		if a.SourcePath < b.SourcePath {
			return -1
		}
		return 1
	}
	if a.ID < b.ID {
		return -1
	}
	if a.ID > b.ID {
		return 1
	}
	return 0
}

func resolutionPixels(it db.MediaItem) int64 {
	if it.Width == nil || it.Height == nil {
		return 0
	}
	return int64(*it.Width) * int64(*it.Height)
}

func effectiveTimestamp(it db.MediaItem) time.Time {
	if it.ExifTakenAt != nil {
		return *it.ExifTakenAt
	}
	if it.FileCreatedAt != nil {
		return *it.FileCreatedAt
	}
	return it.FileModifiedAt
}

// FindExactDuplicates clusters active media items that share the exact same
// xxHash-64 digest and pre-selects a keeper using priority.
func FindExactDuplicates(items []db.MediaItem, priority []TieBreakerCriterion) []db.DuplicateGroupInput {
	byHash := make(map[string][]db.MediaItem)
	for _, it := range items {
		if it.Status != db.MediaStatusActive || it.XXHash64 == "" {
			continue
		}
		byHash[it.XXHash64] = append(byHash[it.XXHash64], it)
	}

	var hashes []string
	for h, grp := range byHash {
		if len(grp) >= 2 {
			hashes = append(hashes, h)
		}
	}
	sort.Strings(hashes)

	out := make([]db.DuplicateGroupInput, 0, len(hashes))
	for _, h := range hashes {
		grp := byHash[h]
		keeper := SelectKeeper(grp, priority)
		keeperID := keeper.ID

		members := make([]db.DuplicateMember, 0, len(grp))
		for _, it := range grp {
			dec := db.DecisionUndecided
			if it.ID == keeperID {
				dec = db.DecisionKeep
			}
			members = append(members, db.DuplicateMember{
				MediaID:          it.ID,
				DistanceToKeeper: 0,
				Decision:         dec,
			})
		}
		out = append(out, db.DuplicateGroupInput{
			Group: db.DuplicateGroup{
				GroupType:     db.DuplicateGroupExact,
				SignatureKey:  h,
				KeeperMediaID: &keeperID,
			},
			Members: members,
		})
	}
	return out
}

// FindPerceptualDuplicates clusters perceptually similar images and GIFs within
// opts.EffectiveMaxHamming() using keeper-anchored groups. Each member must match
// its group's keeper directly, preventing transitive similarity chains from
// merging large sets of unrelated media.
func FindPerceptualDuplicates(
	items []db.MediaItem,
	opts PerceptualConfig,
	priority []TieBreakerCriterion,
) []db.DuplicateGroupInput {
	if opts.Mode == "" {
		opts.Mode = MatchBothAverage
	}
	maxHamming := opts.EffectiveMaxHamming()

	// Filter eligible active images/GIFs with required perceptual hashes.
	candidates := filterPerceptualCandidates(items, opts, priority)
	if len(candidates) < 2 {
		return nil
	}

	// In MatchBothAverage mode, dp + dd <= 2*maxHamming allows dp up to
	// 2*maxHamming when dd == 0, so widen the primary-hash prefilter.
	treeRadius := maxHamming
	if opts.Mode == MatchBothAverage {
		treeRadius = min(64, maxHamming*2)
	}

	primary := make([]uint64, len(candidates))
	var secondary []uint64
	if opts.Mode != MatchPHashOnly && opts.Mode != MatchDHashOnly {
		secondary = make([]uint64, len(candidates))
	}
	for i, item := range candidates {
		primary[i] = primaryHash(item, opts.Mode)
		if secondary != nil {
			secondary[i] = *item.DHash64
		}
	}
	edges := findPerceptualEdges(primary, secondary, treeRadius, maxHamming, opts.Mode)
	neighborOffsets, neighbors := compactNeighbors(len(candidates), edges)

	// Visit the strongest deterministic keeper candidates first. Assigning each
	// candidate once makes groups disjoint and avoids transitive chain inflation.
	ordered := make([]int, len(candidates))
	for i := range ordered {
		ordered[i] = i
	}
	sort.Slice(ordered, func(i, j int) bool {
		return compareCandidates(candidates[ordered[i]], candidates[ordered[j]], priority) < 0
	})
	assigned := make([]bool, len(candidates))
	out := make([]db.DuplicateGroupInput, 0)
	for _, keeperIdx := range ordered {
		if assigned[keeperIdx] {
			continue
		}
		keeper := candidates[keeperIdx]
		membersIdx := []int{keeperIdx}
		for _, idx := range neighbors[neighborOffsets[keeperIdx]:neighborOffsets[keeperIdx+1]] {
			if assigned[idx] {
				continue
			}
			assigned[idx] = true
			membersIdx = append(membersIdx, idx)
		}
		if len(membersIdx) < 2 {
			assigned[keeperIdx] = true
			continue
		}
		assigned[keeperIdx] = true
		grp := make([]db.MediaItem, 0, len(membersIdx))
		for _, idx := range membersIdx {
			grp = append(grp, candidates[idx])
		}
		keeperID := keeper.ID

		members := make([]db.DuplicateMember, 0, len(grp))
		for _, it := range grp {
			dec := db.DecisionUndecided
			if it.ID == keeperID {
				dec = db.DecisionKeep
			}
			members = append(members, db.DuplicateMember{
				MediaID:          it.ID,
				DistanceToKeeper: perceptualDistance(it, keeper, opts.Mode),
				Decision:         dec,
			})
		}
		out = append(out, db.DuplicateGroupInput{
			Group: db.DuplicateGroup{
				GroupType:     db.DuplicateGroupPerceptual,
				SignatureKey:  fmt.Sprintf("%016x", primaryHash(keeper, opts.Mode)),
				KeeperMediaID: &keeperID,
			},
			Members: members,
		})
	}
	return out
}

type perceptualEdge struct{ a, b int }

// findPerceptualEdges scans the upper triangle with striped rows, storing only
// matching pairs. Hashes are packed contiguously and the hot loop uses scalar
// bit counts without dereferencing MediaItem pointers.
func findPerceptualEdges(primary, secondary []uint64, primaryRadius, maxHamming int, mode PerceptualMatchMode) []perceptualEdge {
	n := len(primary)
	workers := runtime.NumCPU()
	if workers < 1 {
		workers = 1
	}
	if workers > n {
		workers = n
	}
	localEdges := make([][]perceptualEdge, workers)
	var wg sync.WaitGroup
	for worker := 0; worker < workers; worker++ {
		wg.Add(1)
		go func(worker int) {
			defer wg.Done()
			var found []perceptualEdge
			for i := worker; i < n; i += workers {
				pi := primary[i]
				switch mode {
				case MatchPHashOnly, MatchDHashOnly:
					for j := i + 1; j < n; j++ {
						if bits.OnesCount64(pi^primary[j]) <= maxHamming {
							found = append(found, perceptualEdge{a: i, b: j})
						}
					}
				case MatchBothAll:
					si := secondary[i]
					for j := i + 1; j < n; j++ {
						primaryDistance := bits.OnesCount64(pi ^ primary[j])
						if primaryDistance > primaryRadius {
							continue
						}
						if bits.OnesCount64(si^secondary[j]) <= maxHamming {
							found = append(found, perceptualEdge{a: i, b: j})
						}
					}
				default: // MatchBothAverage
					si := secondary[i]
					for j := i + 1; j < n; j++ {
						primaryDistance := bits.OnesCount64(pi ^ primary[j])
						if primaryDistance > primaryRadius {
							continue
						}
						secondaryDistance := bits.OnesCount64(si ^ secondary[j])
						if primaryDistance+secondaryDistance <= maxHamming*2 {
							found = append(found, perceptualEdge{a: i, b: j})
						}
					}
				}
			}
			localEdges[worker] = found
		}(worker)
	}
	wg.Wait()
	edgeCount := 0
	for _, found := range localEdges {
		edgeCount += len(found)
	}
	edges := make([]perceptualEdge, 0, edgeCount)
	for _, found := range localEdges {
		edges = append(edges, found...)
	}
	sort.Slice(edges, func(i, j int) bool {
		if edges[i].a != edges[j].a {
			return edges[i].a < edges[j].a
		}
		return edges[i].b < edges[j].b
	})
	return edges
}

// compactNeighbors builds CSR-style adjacency arrays. Sorted edges ensure each
// candidate's neighbor list is stable regardless of worker scheduling.
func compactNeighbors(n int, edges []perceptualEdge) ([]int, []int) {
	degrees := make([]int, n)
	for _, edge := range edges {
		degrees[edge.a]++
		degrees[edge.b]++
	}
	offsets := make([]int, n+1)
	for i, degree := range degrees {
		offsets[i+1] = offsets[i] + degree
	}
	neighbors := make([]int, offsets[n])
	cursors := append([]int(nil), offsets[:n]...)
	for _, edge := range edges {
		neighbors[cursors[edge.a]] = edge.b
		cursors[edge.a]++
		neighbors[cursors[edge.b]] = edge.a
		cursors[edge.b]++
	}
	return offsets, neighbors
}

func filterPerceptualCandidates(
	items []db.MediaItem,
	opts PerceptualConfig,
	priority []TieBreakerCriterion,
) []db.MediaItem {
	var eligible []db.MediaItem
	for _, it := range items {
		if it.Status != db.MediaStatusActive {
			continue
		}
		if it.MediaType != db.MediaTypeImage && it.MediaType != db.MediaTypeGIF {
			continue
		}
		if !hasRequiredHashes(it, opts.Mode) {
			continue
		}
		eligible = append(eligible, it)
	}

	if !opts.ExcludeExactDuplicates {
		return eligible
	}

	// Collapse exact-hash twins to their winning representative so identical
	// files are not duplicated across both the Exact and Perceptual tabs.
	byExact := make(map[string][]db.MediaItem)
	var noHash []db.MediaItem
	for _, it := range eligible {
		if it.XXHash64 == "" {
			noHash = append(noHash, it)
			continue
		}
		byExact[it.XXHash64] = append(byExact[it.XXHash64], it)
	}
	var keys []string
	for k := range byExact {
		keys = append(keys, k)
	}
	sort.Strings(keys)

	deduped := make([]db.MediaItem, 0, len(keys)+len(noHash))
	for _, k := range keys {
		deduped = append(deduped, SelectKeeper(byExact[k], priority))
	}
	deduped = append(deduped, noHash...)
	return deduped
}

func hasRequiredHashes(it db.MediaItem, mode PerceptualMatchMode) bool {
	switch mode {
	case MatchPHashOnly:
		return it.PHash64 != nil
	case MatchDHashOnly:
		return it.DHash64 != nil
	default:
		return it.PHash64 != nil && it.DHash64 != nil
	}
}

func primaryHash(it db.MediaItem, mode PerceptualMatchMode) uint64 {
	if mode == MatchDHashOnly && it.DHash64 != nil {
		return *it.DHash64
	}
	if it.PHash64 != nil {
		return *it.PHash64
	}
	return 0
}

func perceptualDistance(a, b db.MediaItem, mode PerceptualMatchMode) int {
	switch mode {
	case MatchPHashOnly:
		return HammingDistance64(*a.PHash64, *b.PHash64)
	case MatchDHashOnly:
		return HammingDistance64(*a.DHash64, *b.DHash64)
	case MatchBothAll:
		dp := HammingDistance64(*a.PHash64, *b.PHash64)
		dd := HammingDistance64(*a.DHash64, *b.DHash64)
		if dd > dp {
			return dd
		}
		return dp
	default: // MatchBothAverage
		dp := HammingDistance64(*a.PHash64, *b.PHash64)
		dd := HammingDistance64(*a.DHash64, *b.DHash64)
		return (dp + dd) / 2
	}
}
