# Change password and admin reset: design

2026-12-18. Status: waiting for review.

## Intent

A user can change their password, and one who forgot it can get back in. Accounts have no email,
and no new outside service is wanted.

## Not in this version

Email reset links, recovery codes, forcing a change after an admin reset, a password strength
meter, deleting accounts.

## Approaches (forgot password)

| Approach | For | Against |
|---|---|---|
| **Admin reset** | Nothing new to run or collect | Depends on the admin |
| Recovery code | Self-service | Codes get lost; existing users must create one |
| Email link | Familiar | Needs an email per account and a sending service |

**Chosen:** admin reset.

## Change password (signed in)

- A **Change password** button by Log out opens a form in the main area: current password, new
  password, repeat new password, **Save** and **Cancel**.
- `POST /api/password` `{current_password, new_password}`. The session says who the user is.
- The new password follows the sign-up rule, 8 to 128 characters. The repeat is checked in the
  browser.
- Success ends the user's **other** sessions, keeps this one and shows "Password changed."
- A wrong current password shows "Your current password is wrong." It is a 400, not a 401, so the
  page does not sign out. Attempts are limited to 10 per 15 minutes per account, cleared on
  success.

## Admin reset

- **Reset password** on each non-admin row of the Usage page, behind the confirm dialog.
- `POST /api/admin/users/{id}/password` (admins only, 404 to anyone else).
- The server makes a random 16-character temporary password and returns it once. It is shown on
  the page until closed, and never stored in plain text or logged.
- All of that user's sessions end.
- Admin accounts cannot be reset this way. A locked-out admin needs someone with server access.

## Sign-in page

A **Forgot password?** link shows: "Ask the person who runs this app to reset your password."

## Auth service

- `ChangePassword(session_token, current_password, new_password)`: needs the internal token, like
  `AuthenticateSession`. It stores the new hash and deletes the other sessions in one transaction.
- `ResetPassword(user_id)`: internal token only, like `ListUsers`. Returns the temporary password
  after storing its hash and deleting all sessions in one transaction.
- No schema change.

## Known limits

A socket already open on another device is checked on its next message, so it is refused then,
not at the moment of the reset. A reply already being generated finishes.

## Testing

Old password stops working and the new one works; other sessions end and this one stays; wrong
current password changes nothing; a non-admin gets 404 on reset; an admin account is refused; no
password reaches any log line. Screenshots of the three new pieces of UI.
