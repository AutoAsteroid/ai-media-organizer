ALTER TABLE assignments
    ADD COLUMN applied_output_path TEXT;

ALTER TABLE operations_log
    ADD COLUMN is_output_relocation INTEGER NOT NULL DEFAULT 0;
