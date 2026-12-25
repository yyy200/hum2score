CREATE TABLE IF NOT EXISTS invites (
  code TEXT PRIMARY KEY,
  name TEXT NOT NULL UNIQUE,
  max INTEGER NOT NULL
);
-- The audio is in KV under the same id until the Mac copies it. Rows stay, so limits keep counting.
CREATE TABLE IF NOT EXISTS takes (
  id TEXT PRIMARY KEY,
  invite TEXT NOT NULL,
  singer TEXT NOT NULL,
  tune TEXT NOT NULL,
  style TEXT NOT NULL,
  sent TEXT NOT NULL,
  copied INTEGER NOT NULL DEFAULT 0,
  deleted INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS takes_invite ON takes (invite);
