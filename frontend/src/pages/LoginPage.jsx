import { useState } from "react";
import { Link, useNavigate } from "react-router-dom";
import { PublicLayout } from "../layouts/PublicLayout";
import { useAuth } from "../context/AuthContext";

export function LoginPage() {
  const { login } = useAuth();
  const navigate = useNavigate();
  const [form, setForm] = useState({ email: "", password: "" });
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);

  function setField(event) {
    setForm((current) => ({ ...current, [event.target.name]: event.target.value }));
  }

  async function onSubmit(event) {
    event.preventDefault();
    setBusy(true);
    setError("");
    try {
      const user = await login(form);
      navigate(user.role === "admin" ? "/admin" : "/dashboard");
    } catch (err) {
      setError(err.message);
    } finally {
      setBusy(false);
    }
  }

  return (
    <PublicLayout>
      <form onSubmit={onSubmit} className="mx-auto my-12 max-w-md card space-y-4">
        <h1 className="font-display text-3xl">Log in</h1>
        <p className="text-sm text-stone-600">Students, general users, and administrators use this same form.</p>
        {error ? <p className="text-sm text-rose-700">{error}</p> : null}
        <label className="block text-sm">
          Email
          <input className="field mt-1" name="email" type="email" required value={form.email} onChange={setField} />
        </label>
        <label className="block text-sm">
          Password
          <input className="field mt-1" name="password" type="password" required value={form.password} onChange={setField} />
        </label>
        <button className="btn-primary w-full" disabled={busy} type="submit">
          {busy ? "Signing in…" : "Log in"}
        </button>
        <p className="text-sm">
          New here? <Link className="font-semibold text-tide-800" to="/register">Create an account</Link>
        </p>
      </form>
    </PublicLayout>
  );
}
