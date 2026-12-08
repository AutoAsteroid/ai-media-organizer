package scanner

import (
	"fmt"
	"sort"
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
			dec := db.DecisionQuarantine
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
// opts.EffectiveMaxHamming() using a BK-tree and union-find connected components.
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

	// Build a BK-tree keyed on the primary 64-bit hash so 10k-50k queries run in ms.
	tree := &bkTree{}
	for idx, it := range candidates {
		tree.insert(primaryHash(it, opts.Mode), idx)
	}

	// In MatchBothAverage mode, dp + dd <= 2*maxHamming allows dp up to 2*maxHamming
	// when dd == 0, so widen the BK-tree prefilter to avoid false negatives.
	treeRadius := maxHamming
	if opts.Mode == MatchBothAverage {
		treeRadius = min(64, maxHamming*2)
	}

	uf := newUnionFind(len(candidates))
	var nearby []int
	for i, it := range candidates {
		nearby = nearby[:0]
		tree.search(primaryHash(it, opts.Mode), treeRadius, &nearby)
		for _, j := range nearby {
			if j <= i {
				continue
			}
			if perceptualMatch(it, candidates[j], opts.Mode, maxHamming) {
				uf.union(i, j)
			}
		}
	}

	components := make(map[int][]int)
	for i := range candidates {
		root := uf.find(i)
		components[root] = append(components[root], i)
	}

	var roots []int
	for root, idxs := range components {
		if len(idxs) >= 2 {
			roots = append(roots, root)
		}
	}
	sort.Ints(roots)

	out := make([]db.DuplicateGroupInput, 0, len(roots))
	for _, root := range roots {
		idxs := components[root]
		grp := make([]db.MediaItem, 0, len(idxs))
		for _, idx := range idxs {
			grp = append(grp, candidates[idx])
		}
		keeper := SelectKeeper(grp, priority)
		keeperID := keeper.ID

		members := make([]db.DuplicateMember, 0, len(grp))
		for _, it := range grp {
			dec := db.DecisionQuarantine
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

func perceptualMatch(a, b db.MediaItem, mode PerceptualMatchMode, maxHamming int) bool {
	switch mode {
	case MatchPHashOnly:
		return HammingDistance64(*a.PHash64, *b.PHash64) <= maxHamming
	case MatchDHashOnly:
		return HammingDistance64(*a.DHash64, *b.DHash64) <= maxHamming
	case MatchBothAll:
		return HammingDistance64(*a.PHash64, *b.PHash64) <= maxHamming &&
			HammingDistance64(*a.DHash64, *b.DHash64) <= maxHamming
	default: // MatchBothAverage
		dp := HammingDistance64(*a.PHash64, *b.PHash64)
		dd := HammingDistance64(*a.DHash64, *b.DHash64)
		return dp+dd <= maxHamming*2
	}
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

// bkTree indexes 64-bit hashes in metric space using Hamming distance.
type bkTree struct {
	root *bkNode
}

type bkNode struct {
	hash     uint64
	indices  []int
	children map[int]*bkNode
}

func (t *bkTree) insert(hash uint64, idx int) {
	if t.root == nil {
		t.root = &bkNode{hash: hash, indices: []int{idx}}
		return
	}
	cur := t.root
	for {
		d := HammingDistance64(hash, cur.hash)
		if d == 0 {
			cur.indices = append(cur.indices, idx)
			return
		}
		if cur.children == nil {
			cur.children = make(map[int]*bkNode)
		}
		next, ok := cur.children[d]
		if !ok {
			cur.children[d] = &bkNode{hash: hash, indices: []int{idx}}
			return
		}
		cur = next
	}
}

func (t *bkTree) search(hash uint64, maxDist int, out *[]int) {
	if t.root == nil {
		return
	}
	stack := []*bkNode{t.root}
	for len(stack) > 0 {
		n := stack[len(stack)-1]
		stack = stack[:len(stack)-1]

		d := HammingDistance64(hash, n.hash)
		if d <= maxDist {
			*out = append(*out, n.indices...)
		}
		lo := d - maxDist
		if lo < 0 {
			lo = 0
		}
		hi := d + maxDist
		for edgeDist, child := range n.children {
			if edgeDist >= lo && edgeDist <= hi {
				stack = append(stack, child)
			}
		}
	}
}

type unionFind struct {
	parent []int
	rank   []int
}

func newUnionFind(n int) *unionFind {
	p := make([]int, n)
	for i := range p {
		p[i] = i
	}
	return &unionFind{parent: p, rank: make([]int, n)}
}

func (u *unionFind) find(x int) int {
	for u.parent[x] != x {
		u.parent[x] = u.parent[u.parent[x]]
		x = u.parent[x]
	}
	return x
}

func (u *unionFind) union(a, b int) {
	ra, rb := u.find(a), u.find(b)
	if ra == rb {
		return
	}
	if u.rank[ra] < u.rank[rb] {
		ra, rb = rb, ra
	}
	u.parent[rb] = ra
	if u.rank[ra] == u.rank[rb] {
		u.rank[ra]++
	}
}
