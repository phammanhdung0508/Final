import { expect, test } from '@playwright/test';

const root = process.env.FRETLINE_TEST_URL;
test.skip(!root, 'Start the demo with a separate test state database and set FRETLINE_TEST_URL.');

test('demo shopper signs in, sees recommendations and history, and signs out', async ({ page }) => {
  await page.goto(root);
  await expect(page.getByRole('heading', { name: 'Most popular electric guitars' })).toBeVisible();
  await expect(page.getByText('Recommended: the Popularity order')).toBeVisible();
  await expect(page.getByRole('heading', { name: 'Recommended for you' })).toHaveCount(0);
  await page.getByRole('button', { name: 'Sign in as demo shopper' }).click();
  const row = page.getByRole('region', { name: 'Recommended for you' });
  await expect(row).toBeVisible();
  await expect(row.getByText('KG + GNN model (step 4, run 1), scored offline from this shopper', { exact: false })).toBeVisible();
  await expect(row.locator('article[data-asin]')).toHaveCount(4);
  await page.getByRole('button', { name: 'Signed in as Demo shopper' }).click();
  await expect(page.getByRole('heading', { name: 'Account' })).toBeVisible();
  await expect(page.getByText('Validation and test data are never shown.', { exact: false })).toBeVisible();
  await expect(page.locator('#purchase-history ~ div article')).toHaveCount(22);
  await expect(page.getByRole('region', { name: 'Recommended for you' }).locator('article[data-asin]')).toHaveCount(4);
  await page.getByRole('button', { name: 'Sign out' }).click();
  await page.getByRole('button', { name: 'Browse', exact: true }).click();
  await expect(page.getByRole('heading', { name: 'Recommended for you' })).toHaveCount(0);
  await expect(page.getByRole('button', { name: 'Sign in as demo shopper' })).toBeVisible();
  await expect(page.getByRole('heading', { name: /Browse listings · not ranked, sorted by listing ID/ })).toBeVisible();
});
