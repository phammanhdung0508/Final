import { expect, test } from '@playwright/test';

const root = process.env.FRETLINE_TEST_URL;
const staffKey = process.env.FRETLINE_VOC_TEST_KEY;
test.skip(!root || !staffKey, 'Start the demo with a seeded VOC database and set its test URL and staff key.');

test('non-staff users are kept out of the dashboard and data API', async ({ page, request }) => {
  const api = await request.get(`${root}/api/voc/overview`);
  expect(api.status()).toBe(403);
  await page.goto(`${root}/?view=voc`);
  await expect(page.getByRole('heading', { name: 'Customer insights' })).toBeVisible();
  await expect(page.getByLabel('Staff key')).toBeVisible();
  await expect.poll(() => new URL(page.url()).searchParams.get('view')).toBe('voc-login');
  await expect(page.getByRole('button', { name: 'Open Customer Insights' })).toBeDisabled();
});

test('login redirects back to a shared VOC page with its filters intact', async ({ page }) => {
  const shared = `${root}/?view=voc&voc_page=explorer&topic=setup_instructions&voc_q=manual`;
  await page.goto(shared);
  await expect(page.getByLabel('Staff key')).toBeVisible();
  await expect.poll(() => new URL(page.url()).searchParams.get('view')).toBe('voc-login');
  const loginAddress = new URL(page.url());
  expect(loginAddress.searchParams.get('view')).toBe('voc-login');
  expect(loginAddress.searchParams.get('voc_return_page')).toBe('explorer');
  expect(loginAddress.searchParams.get('topic')).toBe('setup_instructions');
  await page.getByLabel('Staff key').fill(staffKey);
  await page.getByRole('button', { name: 'Open Customer Insights' }).click();
  await expect(page.getByRole('heading', { name: 'Feedback Explorer' })).toBeVisible();
  const dashboardAddress = new URL(page.url());
  expect(dashboardAddress.searchParams.get('view')).toBe('voc');
  expect(dashboardAddress.searchParams.get('voc_page')).toBe('explorer');
  expect(dashboardAddress.searchParams.get('topic')).toBe('setup_instructions');
  expect(dashboardAddress.searchParams.get('voc_q')).toBe('manual');
  await expect.poll(() => new URL(page.url()).searchParams.get('date_from')).toBe('2023-06-09');
  await expect.poll(() => new URL(page.url()).searchParams.get('date_to')).toBe('2023-09-06');
  await expect(page.getByLabel('Topic')).toHaveValue('setup_instructions');
  await expect(page.getByLabel('Search comments')).toHaveValue('manual');
});

test('staff customer list and details preserve estimates and VOC evidence filters', async ({ page }) => {
  await page.setViewportSize({ width: 390, height: 844 });
  const shared = `${root}/?view=voc&voc_page=preferences&date_from=2023-06-09&date_to=2023-09-06&source=amazon_review&topic=setup_instructions&rating=2&verified=true&voc_q=manual`;
  await page.goto(shared);
  await expect(page.getByLabel('Staff key')).toBeVisible();
  await expect.poll(() => new URL(page.url()).searchParams.get('view')).toBe('voc-login');
  let address = new URL(page.url());
  expect(address.searchParams.get('voc_return_page')).toBe('shoppers');
  expect(address.searchParams.get('topic')).toBe('setup_instructions');
  expect(address.searchParams.get('rating')).toBe('2');
  await page.getByLabel('Staff key').fill(staffKey);
  await page.getByRole('button', { name: 'Open Customer Insights' }).click();
  await expect(page.getByRole('heading', { name: 'Customer list' })).toBeVisible();
  await expect(page.getByRole('button', { name: 'Customers', exact: true })).toHaveAttribute('aria-current', 'page');
  await expect(page.getByRole('heading', { name: 'Anonymous users' })).toBeVisible();
  await expect(page.getByText(/57,439 anonymous users/)).toBeVisible();
  const directoryDimensions = await page.evaluate(() => ({ width: document.documentElement.clientWidth,
    scrollWidth: document.documentElement.scrollWidth }));
  expect(directoryDimensions.scrollWidth).toBeLessThanOrEqual(directoryDimensions.width);
  expect(await page.locator('body').innerText()).not.toMatch(/demo customer/i);
  const supportedProfile = page.locator('.voc-profile-card').first();
  await expect(supportedProfile).toContainText('Saved estimates available');
  await expect(supportedProfile.locator('.voc-customer-rating-summary')).toContainText('Past ratings');
  await expect(supportedProfile.locator('.voc-customer-rating-summary')).toContainText('Rating distribution');
  await expect(supportedProfile.locator('.voc-rating-distribution [role="listitem"]')).toHaveCount(5);
  await expect(supportedProfile.locator('.voc-customer-rating-summary')).toContainText('Last rated');
  expect(await page.locator('body').innerText()).not.toContain('B0C67HCGBR');
  await page.getByRole('button', { name: 'Open example profile' }).click();
  await expect(page.getByRole('heading', { name: /User [A-F0-9]{16}/ })).toBeVisible();
  expect(new URL(page.url()).searchParams.get('voc_profile')).toBeNull();
  await page.getByRole('button', { name: 'Back to user directory' }).click();
  await expect(page.getByRole('heading', { name: 'Customer list' })).toBeVisible();
  await supportedProfile.getByRole('button', { name: /View customer details/ }).click();
  await expect(page.getByRole('heading', { name: /User [A-F0-9]{16}/ })).toBeVisible();
  await expect(page.getByRole('button', { name: 'Customers', exact: true })).toHaveAttribute('aria-current', 'page');
  address = new URL(page.url());
  expect(address.searchParams.get('voc_page')).toBe('shopper');
  expect(address.searchParams.get('voc_profile')).toMatch(/^[a-f0-9]{16}$/);
  expect(address.searchParams.get('topic')).toBe('setup_instructions');
  const preferenceSummary = page.locator('.voc-preference-summary-counts');
  await expect(preferenceSummary.locator('li').nth(0)).toContainText('8');
  await expect(preferenceSummary.locator('li').nth(0)).toContainText('Expected to like');
  await expect(preferenceSummary.locator('li').nth(1)).toContainText('0');
  await expect(preferenceSummary.locator('li').nth(1)).toContainText('Expected to dislike');
  await expect(page.getByRole('heading', { name: 'Rating history' })).toBeVisible();
  await expect(page.getByText('286 ratings', { exact: true })).toBeVisible({ timeout: 30000 });
  await expect(page.locator('.voc-rating-history-table')).toBeHidden();
  await page.getByText('View rating history', { exact: true }).click();
  await expect(page.locator('.voc-rating-history-table tbody tr')).toHaveCount(50, { timeout: 30000 });
  await expect(page.locator('.voc-rating-history-table tbody tr a').first())
    .toHaveAttribute('href', /^https:\/\/www\.amazon\.com\/dp\/[A-Z0-9]{10}$/);
  await expect(page.getByText(/not written reviews/i)).toBeVisible();
  await expect(page.getByText(/Test-set ratings were not used/i)).toBeVisible();
  await expect(page.getByText(/Reproducibility|SHA-256|checkpoint selection metric/i)).toHaveCount(0);
  await expect(page.getByText('No VOC coverage in this extract', { exact: true })).toHaveCount(7);
  await expect(page.getByText(/not observed review ratings or forecasts/i)).toBeVisible();
  const ranks = await page.locator('table.voc-preference-table:not(.voc-rating-history-table) tbody tr td:first-child').allTextContents();
  expect(ranks.map(Number)).toEqual([1, 2, 3, 4, 5, 6, 7, 8]);
  const coveredRow = page.getByRole('row').filter({ hasText: 'B0002F519I' });
  await expect(coveredRow).toContainText('Investigate reviews');
  const dimensions = await page.evaluate(() => ({ width: document.documentElement.clientWidth,
    scrollWidth: document.documentElement.scrollWidth }));
  expect(dimensions.scrollWidth).toBeLessThanOrEqual(dimensions.width);

  await page.reload();
  await expect(page.getByRole('heading', { name: /User [A-F0-9]{16}/ })).toBeVisible();
  await coveredRow.getByRole('button', { name: /Investigate reviews/ }).click();
  await expect(page.getByText('ASIN B0002F519I')).toBeVisible();
  address = new URL(page.url());
  expect(address.searchParams.get('voc_page')).toBe('product');
  expect(address.searchParams.get('product_id')).toBe('B0002F519I');
  expect(address.searchParams.get('date_from')).toBe('2023-06-09');
  expect(address.searchParams.get('date_to')).toBe('2023-09-06');
  expect(address.searchParams.get('source')).toBe('amazon_review');
  expect(address.searchParams.get('topic')).toBe('setup_instructions');
  expect(address.searchParams.getAll('rating')).toEqual(['2']);
  expect(address.searchParams.get('verified')).toBe('true');
  expect(address.searchParams.get('voc_q')).toBe('manual');
  await page.goBack();
  await expect(page.getByRole('heading', { name: /User [A-F0-9]{16}/ })).toBeVisible();
  await page.goBack();
  await expect(page.getByRole('heading', { name: 'Customer list' })).toBeVisible();
});

test('customer rating history stays available when recommendation estimates fail', async ({ page }) => {
  await page.route('**/api/voc/recommendation-preferences', route => route.abort());
  await page.goto(`${root}/?view=voc&voc_page=shopper`);
  await page.getByLabel('Staff key').fill(staffKey);
  await page.getByRole('button', { name: 'Open Customer Insights' }).click();
  await expect(page.getByRole('heading', { name: 'Personalized recommendations could not be generated' })).toBeVisible();
  await expect(page.getByRole('heading', { name: 'Rating history' })).toBeVisible();
  await expect(page.locator('.voc-customer-rating-summary')).toContainText('Past ratings');
  await page.getByText('View rating history', { exact: true }).click();
  await expect(page.locator('.voc-rating-history-table tbody tr')).toHaveCount(50, { timeout: 30000 });
});

test('rating estimates map to explicit preference bands while KG+GNN order stays fixed', async ({ page }) => {
  const ratings = [4, 2, 3.99, 2.01, 3, 1, 5, null];
  await page.route('**/api/voc/recommendation-preferences', async route => {
    const response = await route.fetch();
    const data = await response.json();
    const predictions = data.predictions.map((prediction, index) => {
      const rating = ratings[index];
      return rating === null
        ? { ...prediction, status: 'unavailable', estimated_rating: null, unavailable_reason: 'unsupported_product' }
        : { ...prediction, status: 'available', estimated_rating: rating };
    });
    await route.fulfill({ response, body: JSON.stringify({
      ...data, predictions, supported_product_count: 7, unsupported_product_count: 1,
    }) });
  });
  await page.goto(`${root}/?view=voc&voc_page=shopper`);
  await page.getByLabel('Staff key').fill(staffKey);
  await page.getByRole('button', { name: 'Open Customer Insights' }).click();
  await expect(page.getByRole('heading', { name: 'Expected preference across the top 8' })).toBeVisible({ timeout: 30000 });

  const summary = page.locator('.voc-preference-summary-counts li');
  await expect(summary.nth(0)).toContainText('2');
  await expect(summary.nth(0)).toContainText('Expected to like');
  await expect(summary.nth(1)).toContainText('2');
  await expect(summary.nth(1)).toContainText('Expected to dislike');
  await expect(summary.nth(2)).toContainText('3');
  await expect(summary.nth(2)).toContainText('No clear signal');
  await expect(summary.nth(3)).toContainText('1');
  await expect(summary.nth(3)).toContainText('No estimate');
  await expect(page.locator('.voc-preference-check')).toContainText('Check rank #2');
  await expect(page.locator('.voc-preference-check')).toContainText('2.0 / 5');

  const rankedRows = page.locator('table.voc-preference-table:not(.voc-rating-history-table) tbody tr');
  expect((await rankedRows.locator('td:first-child').allTextContents()).map(Number))
    .toEqual([1, 2, 3, 4, 5, 6, 7, 8]);
  await expect(rankedRows.nth(0)).toContainText('Expected to like');
  await expect(rankedRows.nth(1)).toContainText('Expected to dislike');
  await expect(rankedRows.nth(2)).toContainText('No clear signal');
  await expect(rankedRows.nth(7)).toContainText('No estimate');
  await expect(page.getByRole('columnheader', { name: 'Archived reviews from other customers' })).toBeVisible();
  await expect(page.locator('.voc-rating-history-table')).toBeHidden();
});

test('customer directory paginates and generates estimates for anonymous users', async ({ page }) => {
  await page.goto(`${root}/?view=voc-login`);
  await page.getByLabel('Staff key').fill(staffKey);
  await page.getByRole('button', { name: 'Open Customer Insights' }).click();
  await page.getByRole('button', { name: 'Customers', exact: true }).click();
  await expect(page.getByRole('heading', { name: 'Customer list' })).toBeVisible();

  const firstPage = await page.evaluate(async () => {
    const response = await fetch('/api/voc/customers?page=1&page_size=50', { credentials: 'same-origin' });
    return response.json();
  });
  const secondPage = await page.evaluate(async () => {
    const response = await fetch('/api/voc/customers?page=2&page_size=50', { credentials: 'same-origin' });
    return response.json();
  });
  expect(firstPage.population_total).toBe(57439);
  expect(firstPage.total).toBe(57439);
  expect(firstPage.items).toHaveLength(50);
  expect(secondPage.items).toHaveLength(50);
  const firstRefs = new Set(firstPage.items.map(item => item.profile_ref));
  expect(firstRefs.size).toBe(50);
  expect(secondPage.items.some(item => firstRefs.has(item.profile_ref))).toBe(false);

  const pagination = page.getByRole('navigation', { name: 'User directory pages' });
  await expect(pagination).toContainText('Page 1 of 1149');
  await pagination.getByRole('button', { name: 'Next' }).click();
  await expect(pagination).toContainText('Page 2 of 1149');
  const targetRef = secondPage.items[0].profile_ref;
  await page.getByLabel('Anonymous user reference').fill(targetRef.toUpperCase());
  await page.getByRole('button', { name: 'Search', exact: true }).click();
  await expect(page.getByText('1 matching users', { exact: true })).toBeVisible();
  const resultCard = page.locator('.voc-profile-card');
  await expect(resultCard).toHaveCount(1);
  await expect(resultCard).toContainText(`User ${targetRef.toUpperCase()}`);
  await resultCard.getByRole('button', { name: /View customer details/ }).click();
  await expect(page.getByRole('heading', { name: /User [A-F0-9]{16}/ })).toBeVisible();
  await expect(page.getByRole('heading', { name: 'Expected preference across the top 8' })).toBeVisible({ timeout: 60000 });
  await expect(page.getByText('Recommendation order', { exact: true })).toBeVisible();
  await expect(page.locator('table.voc-preference-table:not(.voc-rating-history-table) tbody tr')).toHaveCount(8);
  await expect(page.getByRole('heading', { name: 'Rating history' })).toBeVisible();
  await page.getByText('View rating history', { exact: true }).click();
  await expect(page.locator('.voc-rating-history-table tbody tr')).toHaveCount(50);
  expect(new URL(page.url()).searchParams.get('voc_profile')).toBe(targetRef);
  expect(await page.locator('body').innerText()).not.toContain('TESTLEAK');
});

test('staff sign-in restores a direct customer-details route', async ({ page }) => {
  await page.goto(`${root}/?view=voc&voc_page=shopper&date_from=2023-06-09&topic=setup_instructions`);
  await expect(page.getByLabel('Staff key')).toBeVisible();
  await expect.poll(() => new URL(page.url()).searchParams.get('voc_return_page')).toBe('shopper');
  let address = new URL(page.url());
  expect(address.searchParams.get('voc_return_page')).toBe('shopper');
  expect(address.searchParams.get('topic')).toBe('setup_instructions');
  await page.getByLabel('Staff key').fill(staffKey);
  await page.getByRole('button', { name: 'Open Customer Insights' }).click();
  await expect(page.getByRole('heading', { name: /User [A-F0-9]{16}/ })).toBeVisible();
  address = new URL(page.url());
  expect(address.searchParams.get('voc_page')).toBe('shopper');
  expect(address.searchParams.get('date_from')).toBe('2023-06-09');
  expect(address.searchParams.get('topic')).toBe('setup_instructions');
  await page.getByRole('button', { name: 'Back to user directory' }).click();
  await expect(page.getByRole('heading', { name: 'Customer list' })).toBeVisible();
  expect(new URL(page.url()).searchParams.get('voc_page')).toBe('shoppers');
});

test('staff dashboard remains usable on a narrow viewport', async ({ page }) => {
  await page.setViewportSize({ width: 390, height: 844 });
  await page.goto(`${root}/?view=voc-login`);
  await page.getByLabel('Staff key').fill(staffKey);
  await page.getByRole('button', { name: 'Open Customer Insights' }).click();
  await expect(page.getByRole('button', { name: 'Sign out' })).toBeVisible();
  await expect(page.getByRole('heading', { name: 'Customer insights' })).toBeVisible();
  const dimensions = await page.evaluate(() => ({ width: document.documentElement.clientWidth,
    scrollWidth: document.documentElement.scrollWidth }));
  expect(dimensions.scrollWidth).toBeLessThanOrEqual(dimensions.width);
  await expect(page.getByRole('button', { name: 'Apply filters' })).toBeVisible();
});

test('overview chart views switch ratings and show products for a selected topic', async ({ page }) => {
  await page.goto(`${root}/?view=voc-login`);
  await page.getByLabel('Staff key').fill(staffKey);
  await page.getByRole('button', { name: 'Open Customer Insights' }).click();
  const chart = page.locator('.voc-insight-chart');
  await expect(chart.getByRole('heading', { name: 'Topic frequency' })).toBeVisible({ timeout: 30000 });
  await chart.getByRole('button', { name: 'Topic change' }).click();
  await expect(chart.getByRole('heading', { name: 'Topic change' })).toBeVisible();
  await expect(chart.locator('.voc-period-legend')).toBeVisible();
  await chart.getByRole('button', { name: 'Rating distribution' }).click();
  await expect(chart.locator('.voc-rating-bars li')).toHaveCount(5);
  await page.locator('.voc-filter-grid').getByLabel('Topic').selectOption('setup_instructions');
  await page.getByRole('button', { name: 'Apply filters' }).click();
  await chart.getByRole('button', { name: 'Products for selected topic' }).click();
  await expect(chart.getByRole('heading', { name: 'Products for selected topic' })).toBeVisible();
  const firstProduct = chart.locator('.voc-product-bars .voc-bar-label').first();
  await expect(firstProduct).toBeVisible();
  await firstProduct.click();
  await expect(page.getByText(/ASIN [A-Z0-9]{10}/)).toBeVisible();
  expect(new URL(page.url()).searchParams.get('topic')).toBe('setup_instructions');
});

test('topic-change comparison opens reviews from the selected period', async ({ page }) => {
  await page.goto(`${root}/?view=voc&voc_page=overview&date_from=2023-06-20&date_to=2023-07-19`);
  await page.getByLabel('Staff key').fill(staffKey);
  await page.getByRole('button', { name: 'Open Customer Insights' }).click();
  const chart = page.locator('.voc-insight-chart');
  await chart.getByRole('button', { name: 'Topic change' }).click();
  const missingParts = chart.locator('.voc-paired-bars li').filter({ hasText: 'Missing parts' });
  await expect(missingParts).toContainText('0 / 2');
  await missingParts.getByRole('button', { name: 'Read 2 previous-period Missing parts reviews' }).click();
  const address = new URL(page.url());
  expect(address.searchParams.get('voc_page')).toBe('explorer');
  expect(address.searchParams.get('date_from')).toBe('2023-05-21');
  expect(address.searchParams.get('date_to')).toBe('2023-06-19');
  expect(address.searchParams.get('topic')).toBe('missing_parts');
  await expect(page.locator('.voc-feedback-card')).toHaveCount(2);
});

test('VOC issue queue prioritizes actionable changes and opens period-matched low-star reviews', async ({ page }) => {
  await page.goto(`${root}/?view=voc-login`);
  await page.getByLabel('Staff key').fill(staffKey);
  await page.getByRole('button', { name: 'Open Customer Insights' }).click();
  const queue = page.locator('.voc-panel[aria-labelledby="voc-rising-title"]');
  await expect(queue.getByRole('heading', { name: 'Rising issues' })).toBeVisible({ timeout: 30000 });
  const queueTop = (await queue.boundingBox()).y;
  const finderTop = (await page.locator('.voc-product-finder').boundingBox()).y;
  expect(queueTop).toBeLessThan(finderTop);
  const priority = queue.getByLabel('Prioritize issues by');
  await priority.selectOption('count');
  await expect(queue.getByRole('row').nth(1)).toContainText('Sound quality');

  const setup = queue.getByRole('row').filter({ hasText: 'Setup instructions unclear' });
  await setup.getByRole('button', { name: 'Current', exact: true }).click();
  let address = new URL(page.url());
  expect(address.searchParams.get('voc_page')).toBe('explorer');
  expect(address.searchParams.get('topic')).toBe('setup_instructions');
  expect(address.searchParams.getAll('rating')).toEqual(['1', '2']);
  expect(address.searchParams.get('date_from')).toBeTruthy();
  await expect(page.locator('.voc-feedback-card')).toHaveCount(4);
  const currentRatings = await page.locator('.voc-feedback-card .voc-rating').allTextContents();
  expect(currentRatings.every(rating => ['1★ rating', '2★ rating'].includes(rating))).toBe(true);

  await page.goBack();
  await expect(queue.getByRole('heading', { name: 'Rising issues' })).toBeVisible();
  await expect(priority).toHaveValue('count');
  await priority.selectOption('increase');
  await page.locator('.voc-trend-panel').getByRole('button', { name: 'Average rating' }).click();
  await expect(page.locator('.voc-trend-panel .voc-chart-grid text')).toHaveText(['5', '4', '3', '2', '1']);
  await expect(queue.getByRole('heading', { name: 'Rising issues' })).toBeVisible();
  await queue.getByRole('button', { name: 'Setup instructions unclear' }).click();
  await expect(page.getByRole('heading', { name: 'Setup instructions unclear' })).toBeVisible();
  await page.getByRole('button', { name: /Read \d+ previous low-star reviews/ }).click();
  address = new URL(page.url());
  expect(address.searchParams.get('voc_page')).toBe('explorer');
  expect(address.searchParams.get('date_from')).not.toBe('2023-06-09');
  expect(address.searchParams.getAll('rating')).toEqual(['1', '2']);
  await page.goBack();
  await expect(page.getByRole('heading', { name: 'Setup instructions unclear' })).toBeVisible();
  await page.getByRole('button', { name: '← Rising issues' }).click();
  await expect(queue.getByRole('heading', { name: 'Rising issues' })).toBeVisible();
  await expect(page.locator('.voc-trend-panel').getByRole('button', { name: 'Average rating' })).toHaveClass(/selected/);
  await expect(queue.getByLabel('Prioritize issues by')).toHaveValue('increase');
  expect(new URL(page.url()).searchParams.get('topic') || '').toBe('');
});

test('VOC issue drill-downs return review-card products to product investigation', async ({ page }) => {
  await page.goto(`${root}/?view=voc-login`);
  await page.getByLabel('Staff key').fill(staffKey);
  await page.getByRole('button', { name: 'Open Customer Insights' }).click();
  const queue = page.locator('.voc-panel[aria-labelledby="voc-rising-title"]');
  await expect(queue.getByRole('heading', { name: 'Rising issues' })).toBeVisible({ timeout: 30000 });
  await queue.getByRole('row').filter({ hasText: 'Setup instructions unclear' })
    .getByRole('button', { name: 'Current', exact: true }).click();
  const product = page.locator('.voc-feedback-card .voc-feedback-product').first();
  await expect(product).toBeVisible();
  const productId = (await product.innerText()).match(/[A-Z0-9]{10}/)?.[0];
  expect(productId).toBeTruthy();
  await product.click();
  const address = new URL(page.url());
  expect(address.searchParams.get('voc_page')).toBe('product');
  expect(address.searchParams.get('product_id')).toBe(productId);
  expect(address.searchParams.get('topic')).toBe('setup_instructions');
});

test('staff can follow a rising issue to matching product reviews with filters preserved', async ({ page }) => {
  await page.goto(`${root}/?view=voc-login`);
  await page.getByLabel('Staff key').fill(staffKey);
  await page.getByRole('button', { name: 'Open Customer Insights' }).click();
  await expect(page.getByRole('button', { name: 'Sign out' })).toBeVisible();
  await expect(page.getByRole('heading', { name: 'Rising issues' })).toBeVisible({ timeout: 30000 });
  const setupIssue = page.locator('.voc-panel[aria-labelledby="voc-rising-title"]')
    .getByRole('button', { name: 'Setup instructions unclear' });
  await expect(setupIssue).toBeVisible();
  await setupIssue.click();
  await expect(page.getByRole('heading', { name: 'Setup instructions unclear' })).toBeVisible();
  const currentPeriod = page.getByRole('article').filter({ hasText: 'Current period' }).first();
  await expect(currentPeriod).toContainText('n = 26');
  await expect(page.getByRole('heading', { name: 'Affected products' })).toBeVisible();

  const firstProduct = page.getByRole('row').nth(1);
  const productId = (await firstProduct.locator('td').nth(0).innerText()).match(/[A-Z0-9]{10}/)?.[0];
  expect(productId).toBeTruthy();
  const productVolume = Number((await firstProduct.locator('td').nth(1).innerText()).trim());
  await firstProduct.locator('td').nth(0).getByRole('button').click();
  await expect(page.locator('h1').first()).toBeVisible();
  await expect(page.getByText(new RegExp(`ASIN ${productId}`))).toBeVisible();
  const address = new URL(page.url());
  expect(address.searchParams.get('voc_page')).toBe('product');
  expect(address.searchParams.get('topic')).toBe('setup_instructions');
  expect(address.searchParams.get('product_id')).toBe(productId);
  expect(address.searchParams.get('date_from')).toBeTruthy();
  expect(address.searchParams.get('date_to')).toBeTruthy();
  await expect(page.getByText(`${productVolume} reviews match these filters`, { exact: true })).toBeVisible();
  await expect(page.locator('.voc-feedback-card').first()).toBeVisible();
  await expect(page.locator('.voc-feedback-card mark').first()).toBeVisible();

  await page.goBack();
  await expect(page.getByRole('heading', { name: 'Setup instructions unclear' })).toBeVisible();
  await page.getByRole('button', { name: 'Open Feedback Explorer' }).click();
  await expect(page.getByText('26 reviews match these filters', { exact: true })).toBeVisible();
});

test('overview opens matching reviews with its active filters preserved', async ({ page }) => {
  await page.goto(`${root}/?view=voc-login`);
  await page.getByLabel('Staff key').fill(staffKey);
  await page.getByRole('button', { name: 'Open Customer Insights' }).click();
  await page.getByLabel('Source').selectOption('amazon_review');
  await page.getByLabel('Topic').selectOption('setup_instructions');
  await page.getByRole('checkbox', { name: '2★' }).check();
  await page.getByLabel('Search comments').fill('manual');
  await page.getByRole('button', { name: 'Apply filters' }).click();
  const openReviews = page.getByRole('button', { name: 'Read matching reviews' });
  await expect(openReviews).toBeVisible();
  await openReviews.click();
  await expect(page.getByRole('heading', { name: 'Feedback Explorer' })).toBeVisible();
  const address = new URL(page.url());
  expect(address.searchParams.get('voc_page')).toBe('explorer');
  expect(address.searchParams.get('date_from')).toBe('2023-06-09');
  expect(address.searchParams.get('date_to')).toBe('2023-09-06');
  expect(address.searchParams.get('source')).toBe('amazon_review');
  expect(address.searchParams.get('topic')).toBe('setup_instructions');
  expect(address.searchParams.getAll('rating')).toEqual(['2']);
  expect(address.searchParams.get('voc_q')).toBe('manual');
});

test('overview product triage starts with the highest-volume product', async ({ page }) => {
  await page.goto(`${root}/?view=voc-login`);
  await page.getByLabel('Staff key').fill(staffKey);
  await page.getByRole('button', { name: 'Open Customer Insights' }).click();
  const panel = page.locator('.voc-panel').filter({ has: page.getByRole('heading', { name: 'Product triage' }) });
  await expect(panel.getByRole('heading', { name: 'Product triage' })).toBeVisible({ timeout: 30000 });
  const expectedProductId = await page.evaluate(async () => {
    const address = new URL(location.href);
    const params = new URLSearchParams();
    for (const name of ['date_from', 'date_to', 'source', 'topic', 'product_id', 'verified']) {
      const value = address.searchParams.get(name);
      if (value) params.set(name, value);
    }
    for (const rating of address.searchParams.getAll('rating')) params.append('rating', rating);
    params.set('page', '1');
    params.set('page_size', '25');
    const response = await fetch(`/api/voc/products?${params}`, { credentials: 'same-origin' });
    return (await response.json()).items[0]?.product_id;
  });
  expect(expectedProductId).toBeTruthy();
  await expect(panel.getByRole('row').nth(1).locator('td').first()).toContainText(expectedProductId);
});

test('product photos appear in dashboard thumbnails and product investigation', async ({ page }) => {
  const photo = 'data:image/gif;base64,R0lGODlhAQABAAD/ACwAAAAAAQABAAACADs=';
  await page.route('**/api/photo-gallery/**', route => route.fulfill({
    json: [{ src: photo, thumb: photo }],
  }));
  await page.goto(`${root}/?view=voc-login`);
  await page.getByLabel('Staff key').fill(staffKey);
  await page.getByRole('button', { name: 'Open Customer Insights' }).click();
  const triage = page.locator('.voc-panel').filter({ has: page.getByRole('heading', { name: 'Product triage' }) });
  await expect(triage.locator('.voc-product-thumbnail img').first()).toHaveAttribute('src', photo, { timeout: 30000 });
  await page.locator('.voc-filter-grid').getByLabel('Topic').selectOption('setup_instructions');
  await page.getByRole('button', { name: 'Apply filters' }).click();
  const chart = page.locator('.voc-insight-chart');
  await chart.getByRole('button', { name: 'Products for selected topic' }).click();
  await expect(chart.locator('.voc-product-bars .voc-product-thumbnail img').first())
    .toHaveAttribute('src', photo, { timeout: 30000 });
  await chart.locator('.voc-product-bars .voc-bar-label').first().click();
  await expect(page.locator('.voc-product-page-heading .product-gallery img').first())
    .toHaveAttribute('src', photo, { timeout: 30000 });
});

test('product investigation shows a fallback when no gallery or local photo is available', async ({ page }) => {
  await page.route('**/api/photo-gallery/**', route => route.fulfill({ json: [] }));
  await page.route('**/api/photo-links*', route => route.fulfill({ json: { B0BSGM6CQ9: null } }));
  await page.goto(`${root}/?view=voc&voc_page=product&product_id=B0BSGM6CQ9&date_from=2023-06-09&date_to=2023-09-06`);
  await expect(page.getByLabel('Staff key')).toBeVisible();
  await page.getByLabel('Staff key').fill(staffKey);
  await page.getByRole('button', { name: 'Open Customer Insights' }).click();
  await expect(page.locator('.voc-product-page-heading .product-gallery .photo')).toHaveText('No photo');
});

test('product detail uses an available local photo when no direct gallery is returned', async ({ page }) => {
  const photo = 'data:image/gif;base64,R0lGODlhAQABAAD/ACwAAAAAAQABAAACADs=';
  await page.route('**/api/photo-gallery/**', route => route.fulfill({ json: [] }));
  await page.route('**/api/photo-links*', route => route.fulfill({ json: { B0BSGM6CQ9: photo } }));
  await page.goto(`${root}/?view=voc&voc_page=product&product_id=B0BSGM6CQ9&date_from=2023-06-09&date_to=2023-09-06`);
  await expect(page.getByLabel('Staff key')).toBeVisible();
  await page.getByLabel('Staff key').fill(staffKey);
  await page.getByRole('button', { name: 'Open Customer Insights' }).click();
  await expect(page.locator('.voc-product-page-heading .product-gallery img').first()).toHaveAttribute('src', photo);
});

test('staff can find a product by ASIN or title and old Explorer links stay unchanged', async ({ page }) => {
  const productId = 'B0BSGM6CQ9';
  const productTitle = 'Ernie Ball Mondo Slinky Nickelwound Electric Guitar Strings 10.5-52 Gauge';
  await page.goto(`${root}/?view=voc-login`);
  await page.getByLabel('Staff key').fill(staffKey);
  await page.getByRole('button', { name: 'Open Customer Insights' }).click();
  const finder = page.getByLabel('Product name or ASIN');
  const matches = page.getByRole('list', { name: 'Matching products' });
  await finder.fill(productId);
  await matches.getByRole('button', { name: new RegExp(productId) }).click();
  await expect(page.getByRole('heading', { name: productTitle })).toBeVisible();
  await expect(page.getByRole('heading', { name: 'Review count' })).toBeVisible({ timeout: 30000 });
  await expect.poll(() => new URL(page.url()).searchParams.get('date_from')).toBe('2023-06-09');
  await expect.poll(() => new URL(page.url()).searchParams.get('date_to')).toBe('2023-09-06');
  let address = new URL(page.url());
  expect(address.searchParams.get('voc_page')).toBe('product');
  expect(address.searchParams.get('product_id')).toBe(productId);

  await page.reload();
  await expect(page.getByRole('heading', { name: productTitle })).toBeVisible();
  await expect(page.getByRole('heading', { name: 'Review count' })).toBeVisible();
  await page.getByRole('button', { name: 'Overview', exact: true }).click();
  await page.getByLabel('Product name or ASIN').fill(productTitle);
  await page.getByRole('list', { name: 'Matching products' })
    .getByRole('button', { name: new RegExp(productId) }).click();
  await expect(page.getByRole('heading', { name: productTitle })).toBeVisible();

  await page.goto(`${root}/?view=voc&voc_page=explorer&product_id=${productId}&date_from=2023-06-09&date_to=2023-09-06`);
  await expect(page.getByRole('heading', { name: 'Feedback Explorer' })).toBeVisible();
  address = new URL(page.url());
  expect(address.searchParams.get('voc_page')).toBe('explorer');
  await expect(page.getByLabel('Product')).toHaveValue(productId);
});

test('feedback explorer restores sort and page after product investigation', async ({ page }) => {
  await page.goto(`${root}/?view=voc&voc_page=explorer&topic=setup_instructions&date_from=2023-06-09&date_to=2023-09-06`);
  await page.getByLabel('Staff key').fill(staffKey);
  await page.getByRole('button', { name: 'Open Customer Insights' }).click();
  await expect(page.getByText('26 reviews match these filters', { exact: true })).toBeVisible();
  await page.getByLabel('Sort by').selectOption('helpfulness');
  const pagination = page.getByRole('navigation', { name: 'Feedback pages' });
  await pagination.getByRole('button', { name: 'Next' }).click();
  await expect(pagination).toContainText('Page 2 of 2');
  await page.locator('.voc-feedback-card .voc-feedback-product').first().click();
  expect(new URL(page.url()).searchParams.get('voc_page')).toBe('product');
  await page.goBack();
  await expect(page.getByRole('heading', { name: 'Feedback Explorer' })).toBeVisible();
  await expect(page.getByLabel('Sort by')).toHaveValue('helpfulness');
  await expect(page.getByRole('navigation', { name: 'Feedback pages' })).toContainText('Page 2 of 2');
  await expect(page.locator('.voc-feedback-card')).toHaveCount(6);
});

test('product filters remain available when an invalid date range is submitted', async ({ page }) => {
  await page.goto(`${root}/?view=voc&voc_page=product&product_id=B0BSGM6CQ9&date_from=2023-06-09&date_to=2023-09-06`);
  await page.getByLabel('Staff key').fill(staffKey);
  await page.getByRole('button', { name: 'Open Customer Insights' }).click();
  const filters = page.getByRole('form', { name: 'Feedback filters' });
  await filters.getByLabel('Date from').fill('2023-09-06');
  await filters.getByLabel('Date to').fill('2023-06-09');
  await filters.getByRole('button', { name: 'Apply filters' }).click();
  await expect(page.getByRole('alert')).toContainText('Start date must be on or before end date.');
  await expect(filters.getByLabel('Date from')).toHaveValue('2023-09-06');
  await expect(filters.getByRole('button', { name: 'Reset' })).toBeVisible();
  expect(new URL(page.url()).searchParams.get('date_from')).toBe('2023-06-09');
});

test('product summary stays at product-period scope while comments paginate and reset', async ({ page }) => {
  const productId = 'B0BSGM6CQ9';
  const url = `${root}/?view=voc&voc_page=product&product_id=${productId}&date_from=2023-06-09&date_to=2023-09-06`;
  await page.goto(url);
  await expect(page.getByLabel('Staff key')).toBeVisible();
  await page.getByLabel('Staff key').fill(staffKey);
  await page.getByRole('button', { name: 'Open Customer Insights' }).click();
  await expect(page.getByRole('heading', { name: 'Rating breakdown' })).toBeVisible();
  const summary = page.getByRole('region', { name: 'Product review summary' });
  await expect(summary.locator('.voc-product-volume-count')).toHaveText('32');
  await page.getByRole('button', { name: 'Filter comments to 5-star reviews, 28 reviews' }).click();
  const pagination = page.getByRole('navigation', { name: 'Product review pages' });
  await expect(pagination).toContainText('Page 1 of 2');
  await expect(page.locator('.voc-feedback-card')).toHaveCount(20);

  const originalText = await page.evaluate(async () => {
    const address = new URL(location.href);
    const params = new URLSearchParams();
    for (const name of ['date_from', 'date_to', 'source', 'topic', 'product_id', 'verified']) {
      const value = address.searchParams.get(name);
      if (value) params.set(name, value);
    }
    for (const rating of address.searchParams.getAll('rating')) params.append('rating', rating);
    params.set('page', '1');
    params.set('page_size', '20');
    params.set('sort', 'date');
    const response = await fetch(`/api/voc/feedback?${params}`, { credentials: 'same-origin' });
    return (await response.json()).items[0].text;
  });
  await expect(page.locator('.voc-feedback-card').first().locator('.voc-feedback-text')).toHaveText(originalText);

  await pagination.getByRole('button', { name: 'Next' }).click();
  await expect(pagination).toContainText('Page 2 of 2');
  await expect(page.locator('.voc-feedback-card')).toHaveCount(8);
  await page.getByRole('button', { name: 'Filter comments to 4-star reviews, 3 reviews' }).click();
  await expect(pagination).toContainText('Page 1 of 2');
  await expect(page.locator('.voc-feedback-card')).toHaveCount(20);
  await expect(summary.locator('.voc-product-volume-count')).toHaveText('32');
  await page.getByLabel('Sort by').selectOption('helpfulness');
  await expect(page.getByLabel('Sort by')).toHaveValue('helpfulness');
  await expect(pagination).toContainText('Page 1 of 2');
});

test('topic counts filter original comments without changing the product total', async ({ page }) => {
  const productId = 'B0BSGM6CQ9';
  await page.goto(`${root}/?view=voc&voc_page=product&product_id=${productId}&date_from=2023-06-09&date_to=2023-09-06`);
  await expect(page.getByLabel('Staff key')).toBeVisible();
  await page.getByLabel('Staff key').fill(staffKey);
  await page.getByRole('button', { name: 'Open Customer Insights' }).click();
  const summary = page.getByRole('region', { name: 'Product review summary' });
  await expect(summary.locator('.voc-product-volume-count')).toHaveText('32');
  await page.getByRole('button', { name: 'Filter comments to Sound quality, 3 reviews' }).click();
  await expect(page.locator('.voc-feedback-card')).toHaveCount(3);
  await expect(page.getByText('3 reviews match these filters', { exact: true })).toBeVisible();
  await expect(summary.locator('.voc-product-volume-count')).toHaveText('32');
  expect(new URL(page.url()).searchParams.get('topic')).toBe('sound_quality');
});

const contextProfileRef = '0123456789abcdef';
const contextProfile = {
  profile_ref: contextProfileRef,
  recorded_rating_events: 17,
  latest_history_timestamp_ms: 1688169600000,
  rating_counts: { '1': 1, '2': 2, '3': 3, '4': 5, '5': 6 },
  recommendations_available: false,
};
const contextRecommendations = {
  predictions: [
    { rank: 1, product_id: 'B000000001', product_title: 'Yamaha Pacifica', status: 'available', estimated_rating: 4.8, voc_coverage: 'covered' },
    { rank: 2, product_id: 'B000000002', product_title: 'No archive guitar', status: 'available', estimated_rating: 4.5, voc_coverage: 'no_coverage' },
    { rank: 3, product_id: 'B000000003', product_title: 'Squier Telecaster', status: 'available', estimated_rating: 4.1, voc_coverage: 'covered' },
    { rank: 4, product_id: 'B000000004', product_title: 'Ibanez Gio', status: 'unavailable', estimated_rating: null, unavailable_reason: 'unsupported_product', voc_coverage: 'covered' },
    { rank: 5, product_id: 'B000000005', product_title: 'Product five', status: 'available', estimated_rating: 3.9, voc_coverage: 'covered' },
    { rank: 6, product_id: 'B000000006', product_title: 'Product six', status: 'available', estimated_rating: 3.8, voc_coverage: 'covered' },
    { rank: 7, product_id: 'B000000007', product_title: 'Product seven', status: 'available', estimated_rating: 3.7, voc_coverage: 'covered' },
    { rank: 8, product_id: 'B000000008', product_title: 'Product eight', status: 'available', estimated_rating: 3.6, voc_coverage: 'covered' },
  ],
};
const contextPeriod = {
  current: { date_from: '2023-06-09', date_to: '2023-09-06' },
  previous: { date_from: '2023-03-11', date_to: '2023-06-08' },
};

function contextFeedbackResponse(url, counts) {
  const productId = url.searchParams.get('product_id');
  const pageSize = Number(url.searchParams.get('page_size') || 20);
  const total = productId ? counts[productId] || 0 : 1;
  const items = pageSize === 1 || total === 0 ? [] : [{
    id: 'review-context-1', source: 'amazon_review', product_id: productId || 'B000000001',
    product_title: 'Yamaha Pacifica', rating: 2, title: 'Setup instructions', text: 'The setup manual was unclear.',
    created_at_ms: 1688169600000, created_at: '2023-06-30T00:00:00Z', verified: true,
    helpful_votes: 2, matched_topics: [{ topic_id: 'setup_instructions', label: 'Setup instructions',
      rule_id: 'manual', matched_term: 'manual' }],
  }];
  return { items, page: 1, page_size: pageSize, pages: Math.ceil(total / pageSize), total, period: contextPeriod };
}

async function installContextRoutes(page, { profile = contextProfile, counts = {}, failRecommendations = false,
  failCountRequests = 0 } = {}) {
  const countRequests = [];
  const recommendationRequests = [];
  await page.route(/\/api\/voc\/customers\?/, async route => {
    const url = new URL(route.request().url());
    const query = url.searchParams.get('search') || '';
    const items = !query || profile.profile_ref.startsWith(query) ? [profile] : [];
    await route.fulfill({ json: { items, page: Number(url.searchParams.get('page') || 1),
      page_size: 10, pages: items.length ? 1 : 0, total: items.length, population_total: 57439 } });
  });
  await page.route(/\/api\/voc\/customers\/recommendation-supported$/, async route => {
    await route.fulfill({ json: { ...profile, recommendations_available: true } });
  });
  await page.route(new RegExp(`/api/voc/customers/${profile.profile_ref}/recommendation-preferences$`), async route => {
    recommendationRequests.push(route.request().url());
    if (failRecommendations) {
      await route.fulfill({ status: 503, json: { detail: 'Personalized estimates are unavailable' } });
      return;
    }
    await route.fulfill({ json: contextRecommendations });
  });
  await page.route(/\/api\/voc\/recommendation-preferences$/, async route => {
    recommendationRequests.push(route.request().url());
    await route.fulfill({ json: contextRecommendations });
  });
  await page.route(/\/api\/voc\/feedback\?/, async route => {
    const url = new URL(route.request().url());
    if (url.searchParams.get('page_size') === '1') {
      countRequests.push(url);
      if (failCountRequests > 0) {
        failCountRequests -= 1;
        await route.fulfill({ status: 503, json: { detail: 'Review counts are unavailable' } });
        return;
      }
    }
    await route.fulfill({ json: contextFeedbackResponse(url, counts) });
  });
  return { countRequests, recommendationRequests };
}

async function openFilteredFeedbackExplorer(page) {
  await page.goto(`${root}/?view=voc&voc_page=explorer&date_from=2023-06-09&date_to=2023-09-06&source=amazon_review&topic=setup_instructions&rating=2&verified=true&voc_q=manual`);
  await expect(page.getByLabel('Staff key')).toBeVisible();
  await page.getByLabel('Staff key').fill(staffKey);
  await page.getByRole('button', { name: 'Open Customer Insights' }).click();
  await expect(page.getByRole('heading', { name: 'Feedback Explorer' })).toBeVisible();
}

test('Feedback Explorer connects selected-profile ranks to filter-matched archived reviews', async ({ page }) => {
  await page.setViewportSize({ width: 390, height: 844 });
  const { countRequests, recommendationRequests } = await installContextRoutes(page, {
    counts: { B000000001: 18, B000000003: 0, B000000004: 4, B000000005: 3, B000000006: 2, B000000007: 1, B000000008: 6 },
  });
  await openFilteredFeedbackExplorer(page);
  await expect(page.locator('.voc-feedback-card')).toHaveCount(1);
  expect(recommendationRequests).toHaveLength(0);

  await page.getByLabel('Anonymous profile reference').fill(contextProfileRef.slice(0, 4));
  await page.getByRole('button', { name: 'Find profiles' }).click();
  const chooseProfile = page.getByRole('button', { name: /Compare recommendations for User 0123456789ABCDEF/ });
  await expect(chooseProfile).toBeVisible();
  await chooseProfile.click();

  const graph = page.getByRole('list', { name: 'KG+GNN recommendations and matching review evidence' });
  await expect(graph.locator('li')).toHaveCount(8);
  await expect(graph.locator('li').nth(0)).toContainText('#1 of 8');
  await expect(graph.locator('li').nth(0)).toContainText('4.8 / 5 stars');
  await expect(graph.locator('li').nth(0)).toContainText('18 matching reviews');
  await expect(graph.locator('li').nth(1)).toContainText('No archive coverage');
  await expect(graph.locator('li').nth(2)).toContainText('0 matching reviews');
  await expect(graph.locator('li').nth(3)).toContainText('Estimate unavailable');
  await expect(graph.getByRole('button', { name: 'Show reviews' }).first()).toBeVisible();
  await expect.poll(() => countRequests.length).toBe(7);
  for (const request of countRequests) {
    expect(request.searchParams.get('date_from')).toBe('2023-06-09');
    expect(request.searchParams.get('date_to')).toBe('2023-09-06');
    expect(request.searchParams.get('source')).toBe('amazon_review');
    expect(request.searchParams.get('topic')).toBe('setup_instructions');
    expect(request.searchParams.getAll('rating')).toEqual(['2']);
    expect(request.searchParams.get('verified')).toBe('true');
    expect(request.searchParams.get('q')).toBe('manual');
    expect(request.searchParams.get('page_size')).toBe('1');
  }
  await page.getByRole('checkbox', { name: '3★' }).check();
  await page.getByRole('button', { name: 'Apply filters' }).click();
  await expect.poll(() => countRequests.length).toBe(14);
  expect(recommendationRequests).toHaveLength(1);
  for (const request of countRequests.slice(7)) {
    expect(request.searchParams.getAll('rating')).toEqual(['2', '3']);
  }
  const ranks = await graph.locator('.voc-recommendation-rank strong').allTextContents();
  expect(ranks).toEqual(['#1 of 8', '#2 of 8', '#3 of 8', '#4 of 8', '#5 of 8', '#6 of 8', '#7 of 8', '#8 of 8']);
  const dimensions = await page.evaluate(() => ({ width: document.documentElement.clientWidth,
    scrollWidth: document.documentElement.scrollWidth }));
  expect(dimensions.scrollWidth).toBeLessThanOrEqual(dimensions.width);

  await graph.getByRole('button', { name: 'Show reviews' }).first().click();
  await expect(page.locator('.voc-feedback-card')).toContainText('Yamaha Pacifica');
  const address = new URL(page.url());
  expect(address.searchParams.get('voc_page')).toBe('explorer');
  expect(address.searchParams.get('product_id')).toBe('B000000001');
  expect(address.searchParams.get('date_from')).toBe('2023-06-09');
  expect(address.searchParams.get('date_to')).toBe('2023-09-06');
  expect(address.searchParams.get('source')).toBe('amazon_review');
  expect(address.searchParams.get('topic')).toBe('setup_instructions');
  expect(address.searchParams.getAll('rating')).toEqual(['2', '3']);
  expect(address.searchParams.get('verified')).toBe('true');
  expect(address.searchParams.get('voc_q')).toBe('manual');
  await expect(graph.locator('li').nth(2)).toContainText('Outside the active product filter');
});

test('Feedback Explorer uses the saved example estimate artifact when selected', async ({ page }) => {
  const profile = { ...contextProfile, recommendations_available: true };
  const { recommendationRequests } = await installContextRoutes(page, { profile, counts: { B000000001: 1 } });
  await openFilteredFeedbackExplorer(page);
  await page.getByRole('button', { name: 'Use saved example' }).click();
  await expect(page.getByRole('list', { name: 'KG+GNN recommendations and matching review evidence' }).locator('li'))
    .toHaveCount(8);
  expect(recommendationRequests).toHaveLength(1);
  expect(recommendationRequests[0]).toContain('/api/voc/recommendation-preferences');
});

test('Feedback Explorer keeps review browsing usable when selected-profile estimates fail', async ({ page }) => {
  await installContextRoutes(page, { failRecommendations: true });
  await openFilteredFeedbackExplorer(page);
  await page.getByLabel('Anonymous profile reference').fill(contextProfileRef.slice(0, 4));
  await page.getByRole('button', { name: 'Find profiles' }).click();
  await page.getByRole('button', { name: /Compare recommendations for User 0123456789ABCDEF/ }).click();
  await expect(page.getByRole('heading', { name: 'Recommendations are unavailable' })).toBeVisible();
  await expect(page.locator('.voc-feedback-card')).toContainText('Yamaha Pacifica');
  await expect(page.getByRole('heading', { name: 'Feedback Explorer' })).toBeVisible();
});

test('Feedback Explorer retries archived review counts without losing recommendations', async ({ page }) => {
  const { countRequests, recommendationRequests } = await installContextRoutes(page, {
    counts: { B000000001: 18, B000000003: 0 }, failCountRequests: 1,
  });
  await openFilteredFeedbackExplorer(page);
  await page.getByLabel('Anonymous profile reference').fill(contextProfileRef.slice(0, 4));
  await page.getByRole('button', { name: 'Find profiles' }).click();
  await page.getByRole('button', { name: /Compare recommendations for User 0123456789ABCDEF/ }).click();
  const graph = page.getByRole('list', { name: 'KG+GNN recommendations and matching review evidence' });
  await expect(graph.locator('li')).toHaveCount(8);
  await expect(page.getByText(/Review counts are unavailable\.\s+Recommendations remain available\./)).toBeVisible();
  expect(recommendationRequests).toHaveLength(1);
  await page.getByRole('button', { name: 'Retry review counts' }).click();
  await expect(graph.locator('li').nth(0)).toContainText('18 matching reviews');
  await expect(graph.locator('li').nth(2)).toContainText('0 matching reviews');
  await expect.poll(() => countRequests.length).toBe(14);
  expect(recommendationRequests).toHaveLength(1);
  await expect(page.locator('.voc-feedback-card')).toHaveCount(1);
});

const productContextOptions = {
  sources: ['amazon_review'],
  topics: [{ id: 'setup_instructions', label: 'Setup instructions' }],
  products: [
    { product_id: 'B000000003', product_title: 'Squier Telecaster' },
    { product_id: 'B000000004', product_title: 'Ibanez Gio' },
    { product_id: 'B000000009', product_title: 'Unranked Guitar' },
  ],
  assistant_available: false,
};

function productInvestigationSummary(productId) {
  return {
    product_id: productId,
    product_title: productContextOptions.products.find(product => product.product_id === productId)?.product_title || 'Test product',
    period: { date_from: '2023-06-09', date_to: '2023-09-06' },
    volume: 1,
    rating_counts: [
      { rating: 1, count: 0 }, { rating: 2, count: 1 }, { rating: 3, count: 0 },
      { rating: 4, count: 0 }, { rating: 5, count: 0 },
    ],
    topic_counts: [],
  };
}

async function installProductInvestigationRoutes(page, {
  profiles = [contextProfile],
  supportedProfile = { ...contextProfile, recommendations_available: true },
  recommendations = contextRecommendations,
  recommendationsByProfile = {},
  failSaved = 0,
  failGenerated = 0,
  malformedResponses = 0,
  summaryFailure = false,
  feedbackFailure = false,
  deferredProfileRef,
} = {}) {
  const modelRequests = [];
  const reviewRequests = [];
  let savedFailuresRemaining = failSaved;
  let generatedFailuresRemaining = failGenerated;
  let malformedRemaining = malformedResponses;
  let markSlowStarted;
  let completeSlow;
  let releaseSlowResponse;
  const slowStarted = new Promise(resolve => { markSlowStarted = resolve; });
  const slowCompleted = new Promise(resolve => { completeSlow = resolve; });
  const slowResponse = new Promise(resolve => { releaseSlowResponse = resolve; });

  await page.route(/\/api\/voc\/options$/, route => route.fulfill({ json: productContextOptions }));
  await page.route(/\/api\/voc\/customers\?/, async route => {
    const url = new URL(route.request().url());
    const query = url.searchParams.get('search') || '';
    const items = profiles.filter(profile => profile.profile_ref.startsWith(query));
    await route.fulfill({ json: { items, page: Number(url.searchParams.get('page') || 1),
      page_size: 10, pages: items.length ? 1 : 0, total: items.length, population_total: 57439 } });
  });
  await page.route(/\/api\/voc\/customers\/recommendation-supported$/, route =>
    route.fulfill({ json: supportedProfile }));

  async function fulfillRecommendations(route, source, profileRef) {
    modelRequests.push({ source, profileRef, url: route.request().url() });
    if (source === 'saved' && savedFailuresRemaining > 0) {
      savedFailuresRemaining -= 1;
      await route.fulfill({ status: 503, json: { detail: 'Internal ID: raw-user-id-987654321' } });
      return;
    }
    if (source === 'on-demand' && generatedFailuresRemaining > 0) {
      generatedFailuresRemaining -= 1;
      await route.fulfill({ status: 503, json: { detail: 'Internal ID: raw-user-id-987654321' } });
      return;
    }
    if (malformedRemaining > 0) {
      malformedRemaining -= 1;
      await route.fulfill({ json: { predictions: [] } });
      return;
    }
    const response = recommendationsByProfile[profileRef] || recommendations;
    if (profileRef === deferredProfileRef) {
      markSlowStarted();
      await slowResponse;
      await route.fulfill({ json: response });
      completeSlow();
      return;
    }
    await route.fulfill({ json: response });
  }

  await page.route(/\/api\/voc\/customers\/[a-f0-9]{16}\/recommendation-preferences$/, async route => {
    const match = new URL(route.request().url()).pathname.match(/\/customers\/([a-f0-9]{16})\/recommendation-preferences$/);
    await fulfillRecommendations(route, 'on-demand', match?.[1] || '');
  });
  await page.route(/\/api\/voc\/recommendation-preferences$/, route =>
    fulfillRecommendations(route, 'saved', supportedProfile.profile_ref));
  await page.route(/\/api\/voc\/products\/[^/]+\/investigation(?:\?|$)/, async route => {
    if (summaryFailure) {
      await route.fulfill({ status: 503, json: { detail: 'Product review summary is unavailable' } });
      return;
    }
    const productId = new URL(route.request().url()).pathname.split('/').at(-2);
    await route.fulfill({ json: productInvestigationSummary(productId) });
  });
  await page.route(/\/api\/photo-links\?/, async route => {
    const productId = new URL(route.request().url()).searchParams.get('id');
    await route.fulfill({ json: productId ? { [productId]: null } : {} });
  });
  await page.route('**/api/photo-gallery/**', route => route.fulfill({ json: [] }));
  await page.route(/\/api\/voc\/feedback\?/, async route => {
    const url = new URL(route.request().url());
    reviewRequests.push(url);
    if (feedbackFailure) {
      await route.fulfill({ status: 503, json: { detail: 'Archived review results are unavailable' } });
      return;
    }
    const productId = url.searchParams.get('product_id');
    await route.fulfill({ json: contextFeedbackResponse(url, productId ? { [productId]: 1 } : {}) });
  });

  return {
    modelRequests,
    reviewRequests,
    slowStarted,
    slowCompleted,
    releaseSlow: () => releaseSlowResponse(),
  };
}

async function openProductInvestigation(page, productId) {
  await page.goto(`${root}/?view=voc&voc_page=product&product_id=${productId}&date_from=2023-06-09&date_to=2023-09-06`);
  await expect(page.getByLabel('Staff key')).toBeVisible();
  await page.getByLabel('Staff key').fill(staffKey);
  await page.getByRole('button', { name: 'Open Customer Insights' }).click();
  await expect(page.getByRole('heading', { name: /Is this product in the profile/ })).toBeVisible();
}

async function chooseProductProfile(page, profileRef = contextProfileRef) {
  await page.getByLabel('Anonymous profile reference').fill(profileRef.slice(0, 4));
  await page.getByRole('button', { name: 'Find profiles' }).click();
  const profile = page.getByRole('button', { name: new RegExp(`Compare recommendations for User ${profileRef.toUpperCase()}`) });
  await expect(profile).toBeVisible();
  await profile.click();
}

test('Product Investigation model context: shows exact rank and estimate independent of review filters', async ({ page }) => {
  await page.setViewportSize({ width: 1280, height: 900 });
  const { modelRequests, reviewRequests } = await installProductInvestigationRoutes(page);
  await openProductInvestigation(page, 'B000000003');
  await expect(page.locator('.voc-product-model-result')).toHaveCount(0);
  expect(modelRequests).toHaveLength(0);
  await chooseProductProfile(page);

  const result = page.locator('.voc-product-model-result');
  await expect(result).toContainText('On-demand model output');
  await expect(result).toContainText('In this profile’s top eight');
  await expect(result).toContainText('#3 of 8');
  await expect(result).toContainText('4.1 / 5 stars');
  await expect(page.getByRole('heading', { name: 'Review count' })).toBeVisible();
  await expect(page.locator('.voc-feedback-card')).toContainText('The setup manual was unclear.');
  await expect(page.locator('.voc-product-model-context')).toContainText('Archived reviews below are separate evidence');
  expect(modelRequests).toHaveLength(1);
  expect(modelRequests[0].source).toBe('on-demand');
  expect(new URL(page.url()).searchParams.get('voc_profile')).toBeNull();

  await page.getByRole('button', { name: 'Filter comments to 2-star reviews, 1 reviews' }).click();
  await expect(page.locator('.voc-feedback-card')).toHaveCount(1);
  await expect(result).toContainText('#3 of 8');
  expect(modelRequests).toHaveLength(1);
  expect(reviewRequests.length).toBeGreaterThan(1);
  expect(new URL(page.url()).searchParams.getAll('rating')).toEqual(['2']);
  const desktopDimensions = await page.evaluate(() => ({ width: document.documentElement.clientWidth,
    scrollWidth: document.documentElement.scrollWidth }));
  expect(desktopDimensions.scrollWidth).toBeLessThanOrEqual(desktopDimensions.width);
  await page.setViewportSize({ width: 390, height: 844 });
  const mobileDimensions = await page.evaluate(() => ({ width: document.documentElement.clientWidth,
    scrollWidth: document.documentElement.scrollWidth }));
  expect(mobileDimensions.scrollWidth).toBeLessThanOrEqual(mobileDimensions.width);
});

test('Product Investigation model context: distinguishes unavailable estimate from valid absence', async ({ page }) => {
  const savedProfile = { ...contextProfile, recommendations_available: true };
  const { modelRequests } = await installProductInvestigationRoutes(page, { supportedProfile: savedProfile });
  await openProductInvestigation(page, 'B000000004');
  await page.getByRole('button', { name: 'Use saved example' }).click();
  const result = page.locator('.voc-product-model-result');
  await expect(result).toContainText('Saved model output');
  await expect(result).toContainText('#4 of 8');
  await expect(result).toContainText('Estimate unavailable');
  await expect(result).not.toContainText('4.4 / 5 stars');
  expect(modelRequests).toHaveLength(1);

  const finder = page.getByLabel('Product name or ASIN');
  await finder.fill('B000000009');
  await page.getByRole('list', { name: 'Matching products' })
    .getByRole('button', { name: /B000000009/ }).click();
  await expect(result).toContainText('This product is outside this profile’s KG+GNN top eight.');
  await expect(result).not.toContainText('KG+GNN rank');
  await expect(result).not.toContainText('Rating LSTM estimate');
  expect(modelRequests).toHaveLength(1);
});

for (const source of ['saved', 'on-demand']) {
  test(`Product Investigation model context: retries ${source} recommendation failure without losing reviews`, async ({ page }) => {
    const profile = { ...contextProfile, recommendations_available: source === 'saved' };
    const { modelRequests } = await installProductInvestigationRoutes(page, {
      profiles: [profile], supportedProfile: profile,
      failSaved: source === 'saved' ? 1 : 0,
      failGenerated: source === 'on-demand' ? 1 : 0,
    });
    await openProductInvestigation(page, 'B000000003');
    if (source === 'saved') await page.getByRole('button', { name: 'Use saved example' }).click();
    else await chooseProductProfile(page, profile.profile_ref);

    await expect(page.getByRole('heading', { name: 'Recommendations are unavailable' })).toBeVisible();
    await expect(page.getByRole('heading', { name: 'Review count' })).toBeVisible();
    await expect(page.locator('.voc-feedback-card')).toContainText('The setup manual was unclear.');
    await expect(page.locator('body')).not.toContainText('raw-user-id-987654321');
    await expect(page.locator('.voc-product-model-context')).not.toContainText('outside this profile');
    await page.getByRole('button', { name: 'Retry recommendations' }).click();
    await expect(page.locator('.voc-product-model-result')).toContainText(source === 'saved'
      ? 'Saved model output' : 'On-demand model output');
    await expect(page.locator('.voc-product-model-result')).toContainText('#3 of 8');
    expect(modelRequests).toHaveLength(2);
    expect(modelRequests.every(request => request.source === source)).toBe(true);
  });
}

test('Product Investigation model context: malformed predictions are an error, not absence', async ({ page }) => {
  const { modelRequests } = await installProductInvestigationRoutes(page, { malformedResponses: 1 });
  await openProductInvestigation(page, 'B000000009');
  await chooseProductProfile(page);
  await expect(page.getByRole('heading', { name: 'Recommendations are unavailable' })).toBeVisible();
  await expect(page.locator('.voc-product-model-context')).not.toContainText('outside this profile');
  await expect(page.locator('.voc-product-model-result')).toHaveCount(0);
  await page.getByRole('button', { name: 'Retry recommendations' }).click();
  await expect(page.locator('.voc-product-model-result'))
    .toContainText('This product is outside this profile’s KG+GNN top eight.');
  expect(modelRequests).toHaveLength(2);
});

test('Product Investigation model context: a superseded profile response cannot replace the current result', async ({ page }) => {
  const slowProfile = { ...contextProfile, profile_ref: '1111111111111111' };
  const currentProfile = { ...contextProfile, profile_ref: '2222222222222222' };
  const slowPredictions = contextRecommendations.predictions.map((prediction, index) => index === 0
    ? { ...prediction, product_id: 'B000000003', product_title: 'Squier Telecaster', rank: 1 }
    : index === 2
      ? { ...prediction, product_id: 'B000000001', product_title: 'Yamaha Pacifica', rank: 3 }
      : prediction);
  const { modelRequests, slowStarted, slowCompleted, releaseSlow } = await installProductInvestigationRoutes(page, {
    profiles: [slowProfile, currentProfile],
    deferredProfileRef: slowProfile.profile_ref,
    recommendationsByProfile: { [slowProfile.profile_ref]: { ...contextRecommendations, predictions: slowPredictions } },
  });
  await openProductInvestigation(page, 'B000000003');
  await chooseProductProfile(page, slowProfile.profile_ref);
  await slowStarted;
  await page.getByRole('button', { name: 'Choose another profile' }).click();
  await page.getByRole('button', { name: 'Browse profiles' }).click();
  const currentChoice = page.getByRole('button', { name: /Compare recommendations for User 2222222222222222/ });
  await expect(currentChoice).toBeVisible();
  await currentChoice.click();
  const result = page.locator('.voc-product-model-result');
  await expect(result).toContainText('#3 of 8');
  await expect(result).toContainText('4.1 / 5 stars');
  releaseSlow();
  await slowCompleted;
  await expect(page.locator('.voc-recommendation-profile-selected'))
    .toContainText('User 2222222222222222');
  await expect(result).toContainText('#3 of 8');
  await expect(result).toContainText('4.1 / 5 stars');
  expect(modelRequests).toHaveLength(2);
  expect(new URL(page.url()).searchParams.get('voc_profile')).toBeNull();
});

test('Product Investigation model context: stays available when the review summary fails', async ({ page }) => {
  const savedProfile = { ...contextProfile, recommendations_available: true };
  await installProductInvestigationRoutes(page, { supportedProfile: savedProfile, summaryFailure: true });
  await openProductInvestigation(page, 'B000000003');
  await expect(page.getByRole('alert')).toContainText('Product review summary is unavailable');
  await page.getByRole('button', { name: 'Use saved example' }).click();
  await expect(page.locator('.voc-product-model-result')).toContainText('Saved model output');
  await expect(page.locator('.voc-product-model-result')).toContainText('#3 of 8');
});

test('Product Investigation model context: stays visible when archived comments fail', async ({ page }) => {
  const savedProfile = { ...contextProfile, recommendations_available: true };
  await installProductInvestigationRoutes(page, { supportedProfile: savedProfile, feedbackFailure: true });
  await openProductInvestigation(page, 'B000000003');
  await page.getByRole('button', { name: 'Use saved example' }).click();
  await expect(page.locator('.voc-product-model-result')).toContainText('Saved model output');
  await expect(page.locator('.voc-product-model-result')).toContainText('#3 of 8');
  await expect(page.getByRole('alert')).toContainText('Archived review results are unavailable');
  await expect(page.getByRole('heading', { name: 'Review count' })).toBeVisible();
});
