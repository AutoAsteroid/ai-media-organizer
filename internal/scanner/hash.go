package scanner

import (
	"fmt"
	"image"
	"io"
	"math"
	"math/bits"
	"os"
	"sort"

	"github.com/cespare/xxhash/v2"
	"golang.org/x/image/draw"
)

// ComputeXXHash64 streams path and returns its 16-character lowercase hex xxHash-64 digest.
func ComputeXXHash64(path string) (string, error) {
	f, err := os.Open(path)
	if err != nil {
		return "", fmt.Errorf("scanner: open for xxhash %q: %w", path, err)
	}
	defer f.Close()

	h := xxhash.New()
	buf := make([]byte, 64*1024)
	if _, err := io.CopyBuffer(h, f, buf); err != nil {
		return "", fmt.Errorf("scanner: read for xxhash %q: %w", path, err)
	}
	return fmt.Sprintf("%016x", h.Sum64()), nil
}

// HammingDistance64 returns the number of differing bits between two 64-bit hashes.
func HammingDistance64(a, b uint64) int {
	return bits.OnesCount64(a ^ b)
}

// ComputeDHash64 computes a 64-bit horizontal gradient difference hash (9x8 grayscale).
func ComputeDHash64(img image.Image) uint64 {
	gray := resizeToGray(img, 9, 8)
	var hash uint64
	var bit uint
	for y := 0; y < 8; y++ {
		for x := 0; x < 8; x++ {
			if gray[y*9+x] > gray[y*9+x+1] {
				hash |= 1 << bit
			}
			bit++
		}
	}
	return hash
}

// ComputePHash64 computes a 64-bit DCT perceptual hash (32x32 -> 8x8 low-frequency block).
// The DC component (0,0) is excluded from the median calculation so uniform brightness
// shifts do not skew the resulting hash.
func ComputePHash64(img image.Image) uint64 {
	const size = 32
	gray := resizeToGray(img, size, size)

	// Separable 2D Type-II DCT: transform rows first, then columns.
	rowDCT := make([]float64, size*size)
	for y := 0; y < size; y++ {
		dct1D(gray[y*size:(y+1)*size], rowDCT[y*size:(y+1)*size], size)
	}

	colIn := make([]float64, size)
	colOut := make([]float64, size)
	var lowFreq [8][8]float64
	for x := 0; x < 8; x++ {
		for y := 0; y < size; y++ {
			colIn[y] = rowDCT[y*size+x]
		}
		dct1D(colIn, colOut, size)
		for u := 0; u < 8; u++ {
			lowFreq[u][x] = colOut[u]
		}
	}

	// Compute median over the 63 AC coefficients (skipping [0][0] DC).
	ac := make([]float64, 0, 63)
	for u := 0; u < 8; u++ {
		for v := 0; v < 8; v++ {
			if u == 0 && v == 0 {
				continue
			}
			ac = append(ac, lowFreq[u][v])
		}
	}
	sort.Float64s(ac)
	median := ac[len(ac)/2]

	var hash uint64
	var bit uint
	for u := 0; u < 8; u++ {
		for v := 0; v < 8; v++ {
			if !(u == 0 && v == 0) && lowFreq[u][v] > median {
				hash |= 1 << bit
			}
			bit++
		}
	}
	return hash
}

func dct1D(in, out []float64, n int) {
	factor := math.Pi / float64(n)
	for k := 0; k < n; k++ {
		var sum float64
		for i := 0; i < n; i++ {
			sum += in[i] * math.Cos((float64(i)+0.5)*float64(k)*factor)
		}
		out[k] = sum
	}
}

func resizeToGray(src image.Image, w, h int) []float64 {
	dst := image.NewRGBA(image.Rect(0, 0, w, h))
	draw.BiLinear.Scale(dst, dst.Bounds(), src, src.Bounds(), draw.Over, nil)

	luma := make([]float64, w*h)
	for y := 0; y < h; y++ {
		for x := 0; x < w; x++ {
			off := dst.PixOffset(x, y)
			r := float64(dst.Pix[off])
			g := float64(dst.Pix[off+1])
			b := float64(dst.Pix[off+2])
			// BT.601 perceptual luminance.
			luma[y*w+x] = 0.299*r + 0.587*g + 0.114*b
		}
	}
	return luma
}
