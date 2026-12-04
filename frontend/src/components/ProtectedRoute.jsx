import { Navigate } from "react-router-dom";
import { useAuth } from "../context/AuthContext";

export function ProtectedRoute({ children, admin = false }) {
  const { user, ready } = useAuth();
  if (!ready) return <p className="p-8 text-sm text-stone-600">Checking session…</p>;
  if (!user) return <Navigate to="/login" replace />;
  if (admin && user.role !== "admin") return <Navigate to="/dashboard" replace />;
  return children;
}
