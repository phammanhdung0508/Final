import { useCallback, useEffect, useState } from 'react';
import { request } from './api';
import type { Guitar } from './api';

export type Purchase = { parent_asin: string; title: string; rating: number; date: string; photo: string | null };
export type AccountData = {
  available?: boolean; signedIn?: boolean; label: string; history: Purchase[]; recommended: Guitar[];
  model: { run: number }; note: string;
};
export type Account = {
  data: AccountData | undefined;
  signedIn: boolean;
  available: boolean;
  signIn: () => Promise<void>;
  signOut: () => Promise<void>;
};

export function useAccount(): Account {
  const [data, setData] = useState<AccountData>();
  const [available, setAvailable] = useState(false);
  const refresh = useCallback(() => request<Partial<AccountData>>('/api/account').then(value => {
    setAvailable(value.available !== false);
    setData(value.signedIn ? value as AccountData : undefined);
  }).catch(() => { setAvailable(false); setData(undefined); }), []);
  useEffect(() => { void refresh(); }, [refresh]);
  return {
    data, available, signedIn: data !== undefined,
    signIn: () => request('/api/account/sign-in', {}).then(refresh),
    signOut: () => request('/api/account/sign-out', {}).then(refresh),
  };
}
