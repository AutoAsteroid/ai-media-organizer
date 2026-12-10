//go:build windows

package procutil

import (
	"os/exec"
	"syscall"
)

// ConfigureNoWindow prevents GUI applications from opening a console window
// when they launch a subprocess on Windows.
func ConfigureNoWindow(cmd *exec.Cmd) {
	cmd.SysProcAttr = &syscall.SysProcAttr{CreationFlags: 0x08000000}
}
