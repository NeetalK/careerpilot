from app.db import connect

FIELDS = ("id", "company", "role", "status", "applied_on", "next_followup", "notes")
COLUMNS = ", ".join(FIELDS)


def _row(row) -> dict:
    return dict(zip(FIELDS, row))


def add_application(company: str, role: str, status: str, followup_in_days: int,
                    notes: str | None) -> dict:
    with connect() as conn:
        row = conn.execute(
            "INSERT INTO applications (company, role, status, applied_on, next_followup, notes) "
            "VALUES (%(company)s, %(role)s, %(status)s, "
            "        CASE WHEN %(status)s::text = 'applied' THEN current_date END, "
            "        current_date + %(days)s::int, %(notes)s) "
            "ON CONFLICT (lower(company), lower(role)) DO UPDATE SET "
            "    status = EXCLUDED.status, "
            "    next_followup = EXCLUDED.next_followup, "
            "    notes = COALESCE(EXCLUDED.notes, applications.notes) "
            "RETURNING " + COLUMNS,
            {"company": company, "role": role, "status": status,
             "days": followup_in_days, "notes": notes},
        ).fetchone()
    return _row(row)


def update_status(company: str, status: str, role: str | None) -> dict:
    with connect() as conn:
        matches = conn.execute(
            "SELECT id, role FROM applications "
            "WHERE lower(company) = lower(%(company)s) "
            "AND (%(role)s::text IS NULL OR lower(role) = lower(%(role)s))",
            {"company": company, "role": role},
        ).fetchall()
        if not matches:
            return {"error": f"No application found for the company '{company}'."}
        if len(matches) > 1:
            roles = [m[1] for m in matches]
            return {"error": f"There are several roles at '{company}': {roles}. Ask which role."}
        row = conn.execute(
            "UPDATE applications SET status = %s WHERE id = %s RETURNING " + COLUMNS,
            (status, matches[0][0]),
        ).fetchone()
    return _row(row)


def list_applications(status: str | None) -> list[dict]:
    with connect() as conn:
        rows = conn.execute(
            "SELECT " + COLUMNS + " FROM applications "
            "WHERE (%(status)s::text IS NULL OR status = %(status)s) "
            "ORDER BY created_at DESC LIMIT 50",
            {"status": status},
        ).fetchall()
    return [_row(r) for r in rows]


def list_followups(days: int) -> list[dict]:
    with connect() as conn:
        rows = conn.execute(
            "SELECT " + COLUMNS + " FROM applications "
            "WHERE status IN ('applied', 'interview') AND next_followup IS NOT NULL "
            "AND next_followup <= current_date + %(days)s::int "
            "ORDER BY next_followup",
            {"days": days},
        ).fetchall()
    return [_row(r) for r in rows]