const BASE = import.meta.env.VITE_API_BASE_URL || "http://localhost:5000/api";
const TOKEN_KEY = "dental_token";

export function getToken() {
  return localStorage.getItem(TOKEN_KEY);
}

export function setToken(token) {
  if (token) localStorage.setItem(TOKEN_KEY, token);
  else localStorage.removeItem(TOKEN_KEY);
}

async function request(path, { json, form, method = "GET" } = {}) {
  const headers = {};
  const token = getToken();
  if (token) headers.Authorization = `Bearer ${token}`;
  const init = { method, headers };
  if (json !== undefined) {
    headers["Content-Type"] = "application/json";
    init.body = JSON.stringify(json);
  }
  if (form) init.body = form;
  const response = await fetch(`${BASE}${path}`, init);
  const type = response.headers.get("content-type") || "";
  const data = type.includes("application/json") ? await response.json() : null;
  if (!response.ok || data?.success === false) {
    const error = new Error(data?.error || `Request failed (${response.status})`);
    error.status = response.status;
    throw error;
  }
  return data;
}

export async function fetchImageBlob(path) {
  const headers = {};
  const token = getToken();
  if (token) headers.Authorization = `Bearer ${token}`;
  const response = await fetch(`${BASE}${path}`, { headers });
  if (!response.ok) throw new Error("Could not load the stored image.");
  return response.blob();
}

export const api = {
  register: (body) => request("/auth/register", { method: "POST", json: body }),
  login: (body) => request("/auth/login", { method: "POST", json: body }),
  logout: () => request("/auth/logout", { method: "POST" }),
  me: () => request("/auth/me"),
  dashboard: () => request("/dashboard"),
  predict: (file) => {
    const form = new FormData();
    form.append("image", file);
    return request("/predict", { method: "POST", form });
  },
  predictions: () => request("/predictions"),
  prediction: (id) => request(`/predictions/${id}`),
  deletePrediction: (id) => request(`/predictions/${id}`, { method: "DELETE" }),
  gradcam: (id) => request(`/predictions/${id}/gradcam`, { method: "POST" }),
  metrics: () => request("/model/metrics"),
  profile: () => request("/profile"),
  updateProfile: (body) => request("/profile", { method: "PUT", json: body }),
  adminUsers: () => request("/admin/users"),
  adminStats: () => request("/admin/stats"),
  adminPredictions: () => request("/admin/predictions"),
  setUserActive: (id, isActive) =>
    request(`/admin/users/${id}`, { method: "PUT", json: { is_active: isActive } }),
  deleteUser: (id) => request(`/admin/users/${id}`, { method: "DELETE" }),
};
