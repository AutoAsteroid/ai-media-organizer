-- Virtual duplicate triage (skip_on_apply vs quarantine on Apply) and persistent
-- "Duplicate Of" lineage preserved across skip, quarantine, Apply, and Undo.

ALTER TABLE media_items ADD COLUMN skip_on_apply INTEGER NOT NULL DEFAULT 0;
ALTER TABLE media_items ADD COLUMN duplicate_of_media_id TEXT REFERENCES media_items(id) ON DELETE SET NULL;
ALTER TABLE media_items ADD COLUMN duplicate_of_filename TEXT NOT NULL DEFAULT '';
ALTER TABLE media_items ADD COLUMN duplicate_similarity_pct INTEGER NOT NULL DEFAULT 0;
ALTER TABLE media_items ADD COLUMN duplicate_group_type TEXT NOT NULL DEFAULT '';

-- Expand duplicate_members.decision CHECK constraint to include 'skip_on_apply'.
CREATE TABLE duplicate_members_new (
    group_id           TEXT NOT NULL REFERENCES duplicate_groups(id) ON DELETE CASCADE,
    media_id           TEXT NOT NULL REFERENCES media_items(id) ON DELETE CASCADE,
    distance_to_keeper INTEGER NOT NULL DEFAULT 0,
    decision           TEXT NOT NULL DEFAULT 'undecided'
                       CHECK (decision IN ('keep', 'skip_on_apply', 'quarantine', 'undecided')),
    PRIMARY KEY (group_id, media_id)
);

INSERT INTO duplicate_members_new (group_id, media_id, distance_to_keeper, decision)
SELECT group_id, media_id, distance_to_keeper, decision FROM duplicate_members;

DROP TABLE duplicate_members;
ALTER TABLE duplicate_members_new RENAME TO duplicate_members;

-- Older versions defaulted every non-keeper to quarantine, even without user
-- action. Clear that implicit choice so upgrade cannot queue unexpected disk work.
UPDATE duplicate_members SET decision = 'undecided' WHERE decision = 'quarantine';
