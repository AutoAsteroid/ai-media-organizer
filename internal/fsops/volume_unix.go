//go:build !windows

package fsops

import (
	"os"
	"path/filepath"
	"syscall"
)

func isCrossDevicePosix(src, dst string) bool {
	sInfo, err1 := os.Stat(src)
	if err1 != nil {
		return false
	}
	// Walk up destination parents until an existing directory is found.
	cur := filepath.Dir(dst)
	for {
		dInfo, err2 := os.Stat(cur)
		if err2 == nil {
			sStat, ok1 := sInfo.Sys().(*syscall.Stat_t)
			dStat, ok2 := dInfo.Sys().(*syscall.Stat_t)
			if ok1 && ok2 {
				return sStat.Dev != dStat.Dev
			}
			return false
		}
		parent := filepath.Dir(cur)
		if parent == cur {
			return false
		}
		cur = parent
	}
}
