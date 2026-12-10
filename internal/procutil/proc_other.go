//go:build !windows

package procutil

import "os/exec"

// ConfigureNoWindow is a no-op on platforms without Windows console windows.
func ConfigureNoWindow(cmd *exec.Cmd) {}
