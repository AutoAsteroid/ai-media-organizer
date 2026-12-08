ALTER TABLE workspaces ADD COLUMN last_scanned_at TEXT;

UPDATE workspaces
SET last_scanned_at = updated_at
WHERE last_scanned_at IS NULL
  AND EXISTS (
      SELECT 1
      FROM media_items m
      WHERE m.workspace_id = workspaces.id
  );
