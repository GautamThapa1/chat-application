"""Tracker records live in records; the web app saves tracker cards there
(plan 2b). Chat only drops its old table."""


def create_tables(conn) -> None:
    """Pending records now wait in the agent's graph state (record proposals);
    the records themselves live in records."""
    conn.execute("DROP TABLE IF EXISTS tracker_drafts")
