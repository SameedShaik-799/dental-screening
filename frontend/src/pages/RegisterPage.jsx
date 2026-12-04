import { useState } from "react";
import { Link, useNavigate } from "react-router-dom";
import { PublicLayout } from "../layouts/PublicLayout";
import { useAuth } from "../context/AuthContext";

const empty = { name: "", email: "", password: "", confirm_password: "" };

export function RegisterPage() {
  const { register } = useAuth();
  const navigate = useNavigate();
  const [form, setForm] = useState(empty);
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);

  function setField(event) {
    setForm((current) => ({ ...current, [event.target.name]: event.target.value }));
  }

  async function onSubmit(event) {
    event.preventDefault();
    setError("");
    if (form.password !== form.confirm_password) {
      setError("Password and confirmation do not match.");
      return;
    }
    setBusy(true);
    try {
      await register(form);
      navigate("/dashboard");
    } catch (err) {
      setError(err.message);
    } finally {
      setBusy(false);
    }
  }

  return (
    <PublicLayout>
      <form onSubmit={onSubmit} className="mx-auto my-12 max-w-md card space-y-4">
        <h1 className="font-display text-3xl">Register</h1>
        <p className="text-sm text-stone-600">Public registration always creates a user account. Administrators are seeded separately.</p>
        {error ? <p className="text-sm text-rose-700">{error}</p> : null}
        <label className="block text-sm">
          Full name
          <input className="field mt-1" name="name" required minLength={2} value={form.name} onChange={setField} />
        </label>
        <label className="block text-sm">
          Email
          <input className="field mt-1" name="email" type="email" required value={form.email} onChange={setField} />
        </label>
        <label className="block text-sm">
          Password
          <input className="field mt-1" name="password" type="password" required minLength={8} value={form.password} onChange={setField} />
        </label>
        <label className="block text-sm">
          Confirm password
          <input className="field mt-1" name="confirm_password" type="password" required minLength={8} value={form.confirm_password} onChange={setField} />
        </label>
        <button className="btn-primary w-full" disabled={busy} type="submit">
          {busy ? "Creating account…" : "Create account"}
        </button>
        <p className="text-sm">
          Already registered? <Link className="font-semibold text-tide-800" to="/login">Log in</Link>
        </p>
      </form>
    </PublicLayout>
  );
}
