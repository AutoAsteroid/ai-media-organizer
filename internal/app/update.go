package app

import (
	"encoding/json"
	"errors"
	"fmt"
	"net/http"
	"strconv"
	"strings"
	"time"
)

const latestReleaseURL = "https://api.github.com/repos/AutoAsteroid/ai-media-organizer/releases/latest"

type UpdateCheckResult struct {
	AppVersion      string `json:"appVersion"`
	UpdateAvailable bool   `json:"updateAvailable"`
	LatestVersion   string `json:"latestVersion"`
	ReleaseURL      string `json:"releaseUrl"`
}

// SetAppVersion records the version injected into the executable at build time.
func (s *Service) SetAppVersion(version string) {
	s.updateMu.Lock()
	defer s.updateMu.Unlock()
	s.appVersion = strings.TrimSpace(version)
}

// CheckForUpdate checks the latest GitHub release. Non-forced checks are
// cached for this process so returning to the home view never polls GitHub.
func (s *Service) CheckForUpdate(force bool) (UpdateCheckResult, error) {
	return s.checkForUpdate(force, latestReleaseURL, &http.Client{Timeout: 5 * time.Second})
}

func (s *Service) checkForUpdate(force bool, endpoint string, client *http.Client) (UpdateCheckResult, error) {
	s.updateMu.Lock()
	defer s.updateMu.Unlock()
	if !force && s.updateChecked {
		return s.updateResult, nil
	}

	result := UpdateCheckResult{}
	result.AppVersion = s.appVersion
	if !force && (s.appVersion == "" || strings.EqualFold(s.appVersion, "dev")) {
		s.updateChecked = true
		s.updateResult = result
		return result, nil
	}

	req, err := http.NewRequest(http.MethodGet, endpoint, nil)
	if err == nil {
		req.Header.Set("User-Agent", "ai-media-organizer")
		req.Header.Set("Accept", "application/vnd.github+json")
		var resp *http.Response
		resp, err = client.Do(req)
		if err == nil {
			defer resp.Body.Close()
			if resp.StatusCode != http.StatusOK {
				err = fmt.Errorf("GitHub release check returned %s", resp.Status)
			} else {
				var release struct {
					TagName string `json:"tag_name"`
					HTMLURL string `json:"html_url"`
				}
				if decodeErr := json.NewDecoder(resp.Body).Decode(&release); decodeErr != nil {
					err = fmt.Errorf("decode latest release: %w", decodeErr)
				} else if release.TagName == "" || release.HTMLURL == "" {
					err = errors.New("GitHub latest release response is missing its tag or URL")
				} else {
					result.LatestVersion = release.TagName
					result.ReleaseURL = release.HTMLURL
					current, currentOK := semanticVersion(s.appVersion)
					latest, latestOK := semanticVersion(release.TagName)
					result.UpdateAvailable = currentOK && latestOK && compareVersion(latest, current) > 0
				}
			}
		}
	}

	if err != nil {
		if !force {
			s.updateChecked = true
			s.updateResult = result
			return result, nil
		}
		return UpdateCheckResult{}, err
	}
	s.updateChecked = true
	s.updateResult = result
	return result, nil
}

func semanticVersion(value string) ([3]uint64, bool) {
	var version [3]uint64
	value = strings.TrimPrefix(strings.TrimSpace(value), "v")
	if suffix := strings.IndexAny(value, "+-"); suffix >= 0 {
		value = value[:suffix]
	}
	parts := strings.Split(value, ".")
	if len(parts) != 3 {
		return version, false
	}
	for i, part := range parts {
		n, err := strconv.ParseUint(part, 10, 64)
		if err != nil {
			return [3]uint64{}, false
		}
		version[i] = n
	}
	return version, true
}

func compareVersion(a, b [3]uint64) int {
	for i := range a {
		if a[i] > b[i] {
			return 1
		}
		if a[i] < b[i] {
			return -1
		}
	}
	return 0
}
