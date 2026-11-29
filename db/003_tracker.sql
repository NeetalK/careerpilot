CREATE TABLE IF NOT EXISTS applications (
    id             SERIAL PRIMARY KEY,
    company        TEXT NOT NULL,
    role           TEXT NOT NULL,
    status         TEXT NOT NULL DEFAULT 'applied'
                   CHECK (status IN ('saved','applied','interview','offer','rejected','withdrawn')),
    applied_on     DATE,
    next_followup  DATE,
    notes          TEXT,
    created_at     TIMESTAMPTZ DEFAULT now()
);

-- One row per company and role, ignoring upper/lower case
CREATE UNIQUE INDEX IF NOT EXISTS applications_company_role_idx
    ON applications (lower(company), lower(role));