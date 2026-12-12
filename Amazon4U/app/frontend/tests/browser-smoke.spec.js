import { expect, test } from '@playwright/test';

test('launches the configured Chromium browser', async ({ page }) => {
  await page.setContent('<title>Fretline browser smoke check</title>');
  await expect(page).toHaveTitle('Fretline browser smoke check');
});
