import { useState } from "react";
import { useStore } from "../StoreContext.js";
import Icon from "./Icon.jsx";
import Spinner from "./Spinner.jsx";

const FIELDS = [
  ["current", "Current password", "current-password"],
  ["next", "New password", "new-password"],
  ["repeat", "New password again", "new-password"],
];
const EMPTY = { current: "", next: "", repeat: "" };

/** Change your own password. Other devices are signed out; this one stays. */
export default function PasswordPanel() {
  const { state, actions } = useStore();
  const { busy, error, done } = state.password;
  const [values, setValues] = useState(EMPTY);

  async function onSubmit(event) {
    event.preventDefault();
    if (await actions.changePassword(values.current, values.next, values.repeat)) setValues(EMPTY);
  }

  return (
    <div className="password-panel">
      <form id="password-form" noValidate aria-busy={busy} onSubmit={onSubmit}>
        {FIELDS.map(([name, label, autoComplete]) => (
          <label key={name}>
            {label}
            <input
              id={`password-${name === "next" ? "new" : name}`}
              type="password"
              autoComplete={autoComplete}
              maxLength={128}
              readOnly={busy}
              value={values[name]}
              onChange={(e) => setValues({ ...values, [name]: e.target.value })}
            />
          </label>
        ))}
        {error && <p className="pending-error" role="alert">{error}</p>}
        {done && (
          <p className="password-done" role="status">
            <Icon name="check" />
            Password changed. Your other devices were signed out.
          </p>
        )}
        <div className="library-actions">
          <button type="submit" className="button primary" disabled={busy}>
            {busy && <Spinner />}
            {busy ? "Saving…" : "Save"}
          </button>
          <button type="button" className="button secondary" disabled={busy}
            onClick={actions.closePassword}>Cancel</button>
        </div>
      </form>
    </div>
  );
}
