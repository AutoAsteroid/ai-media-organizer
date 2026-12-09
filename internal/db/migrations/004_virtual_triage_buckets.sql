-- Rename the legacy virtual duplicate bucket without changing its stable folder ID.
-- Existing skipped items are projected into the new Skipped bucket from skip_on_apply.
UPDATE folders
SET name = 'Quarantined',
    description = 'Items queued for quarantine during Review & Apply',
    sort_order = 999999,
    updated_at = strftime('%Y-%m-%dT%H:%M:%fZ','now')
WHERE parent_id IS NULL AND is_system = 1 AND lower(name) = 'duplicates';

UPDATE assignments
SET proposed_rel_path = 'Quarantined/' || COALESCE((SELECT filename FROM media_items WHERE id = assignments.media_id), ''),
    updated_at = strftime('%Y-%m-%dT%H:%M:%fZ','now')
WHERE folder_id IN (SELECT id FROM folders WHERE parent_id IS NULL AND is_system = 1 AND lower(name) = 'quarantined');

