package scanner

import (
	"context"
	"os/exec"

	"github.com/AutoAsteroid/ai-media-organizer/internal/procutil"
)

func commandCombinedOutput(ctx context.Context, name string, args ...string) ([]byte, error) {
	cmd := exec.CommandContext(ctx, name, args...)
	procutil.ConfigureNoWindow(cmd)
	return cmd.CombinedOutput()
}
