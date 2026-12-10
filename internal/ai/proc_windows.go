//go:build windows

package ai

import (
	"os/exec"
	"strconv"

	"github.com/AutoAsteroid/ai-media-organizer/internal/procutil"
)

func configureCmdCancellation(cmd *exec.Cmd) {
	procutil.ConfigureNoWindow(cmd)
	cmd.Cancel = func() error {
		if cmd.Process == nil {
			return nil
		}
		// Terminate uv and any spawned Python/downloader child processes immediately.
		killCmd := exec.Command("taskkill", "/T", "/F", "/PID", strconv.Itoa(cmd.Process.Pid))
		procutil.ConfigureNoWindow(killCmd)
		_ = killCmd.Run()
		return cmd.Process.Kill()
	}
}
