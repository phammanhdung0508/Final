import type { Account } from '../account';

export function AccountMenu({ account, active, open }: { account: Account; active: boolean; open: () => void }) {
  if (!account.available) return null;
  if (!account.signedIn) return <button onClick={() => void account.signIn()}>Sign in as demo shopper</button>;
  const label = account.data?.label;
  const buyerName = !label || label === 'Demo shopper' ? 'Alex Morgan' : label;
  return <>
    <button aria-current={active ? 'page' : undefined} onClick={open}>{buyerName}</button>
    <button onClick={() => void account.signOut()}>Sign out</button>
  </>;
}
