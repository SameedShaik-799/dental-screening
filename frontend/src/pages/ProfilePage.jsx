import { useEffect, useState } from "react";
import { api } from "../services/api";
import { useAuth } from "../context/AuthContext";

export function ProfilePage() {
  const { refresh, logout } = useAuth();
  const [profile, setProfile] = useState(null);
  const [name, setName] = useState("");
  const [email, setEmail] = useState("");
  const [passwords, setPasswords] = useState({ current_password: "", new_password: "", confirm_password: "" });
  const [message, setMessage] = useState("");
  const [error, setError] = useState("");

  useEffect(() => {
    api.profile().then((data) => {
      setProfile(data.profile);
      setName(data.profile.name);
      setEmail(data.profile.email);
    }).catch((err) => setError(err.message));
  }, []);

  async function saveDetails(event) {
    event.preventDefault();
    setError("");
    setMessage("");
    try {
      const data = await api.updateProfile({ name, email });
      setProfile(data.profile);
      await refresh();
      setMessage("Profile updated.");
    } catch (err) {
      setError(err.message);
    }
  }

  async function savePassword(event) {
    event.preventDefault();
    setError("");
    setMessage("");
    try {
      await api.updateProfile(passwords);
      setPasswords({ current_password: "", new_password: "", confirm_password: "" });
      setMessage("Password changed.");
    } catch (err) {
      setError(err.message);
    }
  }

  if (!profile && !error) return <p className="text-sm text-stone-600">Loading profile…</p>;

  return (
    <div className="mx-auto max-w-xl space-y-4">
      <h1 className="font-display text-4xl">Profile</h1>
      <p className="text-sm text-stone-600">Role: {profile?.role}</p>
      {message ? <p className="text-sm text-tide-800">{message}</p> : null}
      {error ? <p className="text-sm text-rose-700">{error}</p> : null}
      <form onSubmit={saveDetails} className="card space-y-3">
        <h2 className="font-display text-2xl">Details</h2>
        <label className="block text-sm">Full name<input className="field mt-1" value={name} onChange={(e) => setName(e.target.value)} /></label>
        <label className="block text-sm">Email<input className="field mt-1" type="email" value={email} onChange={(e) => setEmail(e.target.value)} /></label>
        <button className="btn-primary" type="submit">Save details</button>
      </form>
      <form onSubmit={savePassword} className="card space-y-3">
        <h2 className="font-display text-2xl">Change password</h2>
        <label className="block text-sm">Current password<input className="field mt-1" type="password" value={passwords.current_password} onChange={(e) => setPasswords({ ...passwords, current_password: e.target.value })} /></label>
        <label className="block text-sm">New password<input className="field mt-1" type="password" value={passwords.new_password} onChange={(e) => setPasswords({ ...passwords, new_password: e.target.value })} /></label>
        <label className="block text-sm">Confirm new password<input className="field mt-1" type="password" value={passwords.confirm_password} onChange={(e) => setPasswords({ ...passwords, confirm_password: e.target.value })} /></label>
        <button className="btn-primary" type="submit">Change password</button>
      </form>
      <button type="button" className="btn-ghost" onClick={logout}>Log out</button>
    </div>
  );
}
