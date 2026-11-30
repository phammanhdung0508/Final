import type { Account } from '../account';

export function AccountMenu({ account, active, open }: { account: Account; active: boolean; open: () => void }) {
  if (!account.available) return null;
  if (!account.signedIn) return <button onClick={() => void account.signIn()}>Sign in as demo shopper</button>;
  return <>
    <button aria-current={active ? 'page' : undefined} onClick={open}>Signed in as {account.data?.label}</button>
    <button onClick={() => void account.signOut()}>Sign out</button>
  </>;
}
