import { expect, test } from '@playwright/test';

const root = process.env.FRETLINE_TEST_URL;
test.skip(!root, 'Start the demo with a separate test state database and set FRETLINE_TEST_URL.');

test('demo shopper signs in, sees recommendations and history, and signs out', async ({ page }) => {
  await page.goto(root);
  await expect(page.getByRole('heading', { name: 'Most popular', exact: true })).toBeVisible();
  const popularity = page.getByRole('region', { name: 'Most popular' });
  await expect(popularity.getByText(/training data|How popularity is ranked/i)).toHaveCount(0);
  await expect(page.getByRole('heading', { name: 'Recommended for you' })).toHaveCount(0);
  await page.getByRole('button', { name: 'Sign in as demo shopper' }).click();
  const row = page.getByRole('region', { name: 'Recommended for you' });
  await expect(row).toBeVisible();
  await expect(row.getByText(/KG \+ GNN|training data|How these picks are ranked|score .* products offline/i)).toHaveCount(0);
  await expect(row.locator('article[data-asin]')).toHaveCount(8);
  await expect(row.locator('.archive-category').filter({ hasNotText: /^Guitars$/ }).first()).toBeVisible();
  await page.getByRole('button', { name: 'Alex Morgan', exact: true }).click();
  await expect(page.getByRole('heading', { name: 'Account' })).toBeVisible();
  await expect(page.getByText(/Validation and test data/i)).toHaveCount(0);
  const history = page.locator('#purchase-history ~ div article');
  await expect(history).toHaveCount(24);
  await page.getByRole('button', { name: /Show all \d+ purchases/ }).click();
  await expect(history).toHaveCount(286);
  await expect(page.getByRole('region', { name: 'Recommended for you' }).locator('article[data-asin]')).toHaveCount(8);
  await page.getByRole('button', { name: 'Sign out' }).click();
  await page.getByRole('button', { name: 'Browse', exact: true }).click();
  await expect(page.getByRole('heading', { name: 'Recommended for you' })).toHaveCount(0);
  await expect(page.getByRole('button', { name: 'Sign in as demo shopper' })).toBeVisible();
  await expect(page.getByRole('heading', { name: 'Browse all instruments' })).toBeVisible();
});
