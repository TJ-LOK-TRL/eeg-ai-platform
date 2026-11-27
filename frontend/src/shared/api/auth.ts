import { apiClient } from './client';

export interface User {
  id: number;
  username: string;
  created_at: string;
}

export interface AuthOptions {
  allow_registration: boolean;
}

export async function getAuthOptions(): Promise<AuthOptions> {
  const response = await apiClient.get<AuthOptions>('/api/auth/options');
  return response.data;
}

// The signed-in user - rejects with a 401 when there's no valid session.
export async function getCurrentUser(): Promise<User> {
  const response = await apiClient.get<User>('/api/auth/me');
  return response.data;
}

export async function login(username: string, password: string): Promise<User> {
  const response = await apiClient.post<User>('/api/auth/login', { username, password });
  return response.data;
}

export async function register(username: string, password: string): Promise<User> {
  const response = await apiClient.post<User>('/api/auth/register', { username, password });
  return response.data;
}

export async function logout(): Promise<void> {
  await apiClient.post('/api/auth/logout');
}
