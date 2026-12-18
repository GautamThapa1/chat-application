# Change Password and Admin Reset Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Signed-in users can change their password, and an admin can reset a forgotten one.

**Architecture:** Two token-only RPCs on the auth service, two web routes, and three small pieces of UI. No schema change.

**Tech Stack:** gRPC, FastAPI, SQLCipher, React.

**Spec:** [2026-12-18-passwords-design.md](../specs/2026-12-18-passwords-design.md)

## Global Constraints

- Password length 8 to 128, the sign-up rule.
- Exact words: `Change password`, `Password changed.`, `Your current password is wrong.`, `Reset password`, `Forgot password?`, `Ask the person who runs this app to reset your password.`
- No password, temporary or not, reaches a log line.
- `make proto` after the proto edit; never hand-edit `backend/generated/`.
- Commit per task in the repo's style; do not push.

## Review Focus

1. Wrong current password keeps the user signed in (400, never 401) (Task 2).
2. New password shorter than 8 or over 128: refused, old one still works (Task 1).
3. Change password with an expired session: back to sign-in, nothing changed (Task 1).
4. Closing the Usage page or signing out removes the shown temporary password from memory (Task 3).
5. Double-pressing Save sends one request (Task 3).

---

### Task 1: Auth service

**Files:** Modify `backend/proto/auth.proto`, `backend/auth/store.py`, `backend/auth/servicer.py`. Test `backend/auth/test_auth_service.py`.

**Produces:**
- `store.change_password(token: str, current: str, new: str) -> bool`: False if the session is not live; raises `InvalidInput` for a wrong current password or a bad new one.
- `store.reset_password(user_id: int) -> str | None`: `secrets.token_urlsafe(12)` (16 characters); None if no such user.
- `rpc ChangePassword(ChangePasswordRequest{session_token, current_password, new_password}) returns (ChangePasswordResponse{})`: `UNAUTHENTICATED` for a dead session, `INVALID_ARGUMENT` for `InvalidInput`.
- `rpc ResetPassword(ResetPasswordRequest{user_id}) returns (ResetPasswordResponse{temporary_password})`: `NOT_FOUND` if unknown.
- Both in `TOKEN_ONLY_METHODS`.

- [ ] **Step 1: Failing tests**
```python
def test_change_password_keeps_only_this_session(auth_db):
    uid = store.register_user("sam", "old-password")
    mine, other = store.create_session(uid), store.create_session(uid)
    assert store.change_password(mine, "old-password", "new-password")
    assert store.authenticate("sam", "old-password") is None
    assert store.authenticate("sam", "new-password") == uid
    assert store.get_session_identity(mine) and not store.get_session_identity(other)

@pytest.mark.parametrize("current,new", [("wrong-password", "new-password"),
                                         ("old-password", "short"),
                                         ("old-password", "x" * 129)])
def test_refused_change_changes_nothing(auth_db, current, new):
    uid = store.register_user("sam", "old-password")
    mine, other = store.create_session(uid), store.create_session(uid)
    with pytest.raises(store.InvalidInput):
        store.change_password(mine, current, new)
    assert store.authenticate("sam", "old-password") == uid
    assert store.get_session_identity(other)

def test_reset_ends_every_session(auth_db):
    uid = store.register_user("sam", "old-password")
    token = store.create_session(uid)
    temporary = store.reset_password(uid)
    assert len(temporary) == 16 and store.authenticate("sam", temporary) == uid
    assert not store.get_session_identity(token)
    assert store.reset_password(uid + 1) is None
```
Also: a dead token returns False; both RPCs are refused without the internal token. Use the file's existing database fixture in place of `auth_db` if its name differs.
- [ ] **Step 2:** `DATABASE_KEY=test-key uv run pytest backend/auth -q`, expect failures.
- [ ] **Step 3:** Implement. Hash outside the transaction; update the hash and delete sessions inside one `with conn`. `make proto`.
- [ ] **Step 4:** Run `backend/auth` and `tests/test_internal_auth.py`, expect pass.
- [ ] **Step 5:** `feat(auth): change and reset passwords`

### Task 2: Web routes

**Files:** Modify `backend/orchestrator/auth.py`, `backend/orchestrator/admin.py`, `tests/orchestrator/fake_auth.py`. Test `tests/orchestrator/test_auth_routes.py`, `tests/test_admin_usage.py`.

**Consumes:** Task 1 RPCs.

**Produces:**
- `POST /api/password` `{current_password, new_password}` → `{ok: true}`; 400 with the message; 401 signed out; 429 on the 11th try in 15 minutes, using `login_limit_retry_after(f"password:{user_id}")` and `clear_login_limit` on success (a username cannot contain `:`).
- `POST /api/admin/users/{id}/password` → `{temporary_password}`; 404 to a non-admin or unknown user; 400 `That account cannot be reset.` for an admin or `id < 1`. Logs `Admin reset password for user_id=%d`.

- [ ] Failing tests for every status above, plus: the reset response is `Cache-Control: no-store`, and no password appears in `caplog` for either route.
- [ ] Implement, adding both methods to the fake auth stub. Run the two test files.
- [ ] `feat(auth): password routes`

### Task 3: Screens

**Files:** Create `frontend/src/components/PasswordPanel.jsx`. Modify `chatStore.js`, `App.jsx`, `components/Sidebar.jsx`, `components/AuthScreen.jsx`, `components/AdminPanel.jsx`, `index.css`, `App.test.jsx`, `CLAUDE.md`.

**Consumes:** Task 2 routes.

**Produces:** `state.password = {open, busy, error, done}`; `state.admin.reset = {username, temporary} | null`; actions `openPassword, closePassword, changePassword(current, next, repeat), resetPassword(userId, username), dismissReset`.

- **Change password:** an icon button beside Log out opens the panel in the main area, as `state.admin.open` does; opening a chat or Usage closes it. Fields current, new, repeat; **Save** (primary) and **Cancel**. A mismatch shows `The new passwords do not match.` without a request. Success clears the fields and shows `Password changed.`
- **Reset:** a secondary button in each non-admin row. `askConfirm("Reset the password for {username}? They will be signed out.", "Reset password")`, then a notice with the temporary password and a **Done** button.
- **Sign-in page:** in log-in mode only, a `Forgot password?` link button toggles the fixed sentence.

- [ ] Failing vitest cases named `password ...`: mismatch sends nothing; a 400 shows its message and stays signed in; a second Save while busy sends nothing; success message; reset asks first, shows the password, and `dismissReset`, closing Usage and signing out each clear it; the forgot link is absent when registering.
- [ ] Implement; `cd frontend && npm test && npm run build`.
- [ ] Note the routes and RPCs in `CLAUDE.md`. Run `DATABASE_KEY=test-key make test`.
- [ ] Rebuild Docker and screenshot the three screens; say which could not be captured (the signed-in ones need a login).
- [ ] `feat(web): change password, admin reset, forgot-password note`
