//go:build windows

package fsops

// isCrossDevicePosix is unused on Windows where volume letters determine drive boundaries.
func isCrossDevicePosix(src, dst string) bool {
	return false
}
