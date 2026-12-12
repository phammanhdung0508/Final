import { expect, test } from '@playwright/test';

const root = process.env.FRETLINE_TEST_URL;
const staffKey = process.env.FRETLINE_VOC_TEST_KEY;
test.skip(!root || !staffKey, 'Start the fake Ask VOC demo and set its URL and staff key.');

test('Ask VOC uses the active dashboard context and shows evidence with its scope', async ({ page }) => {
  await page.setViewportSize({ width: 1920, height: 1080 });
  const requests = [];
  page.on('request', request => {
    if (request.url().endsWith('/api/voc/assistant') && request.method() === 'POST') {
      requests.push(JSON.parse(request.postData() || '{}'));
    }
  });
  await page.goto(`${root}/?view=voc-login&voc_return_page=overview&date_from=2023-06-09&date_to=2023-09-06&source=amazon_review`);
  await page.getByLabel('Staff key').fill(staffKey);
  await page.getByRole('button', { name: 'Open Customer Insights' }).click();
  await expect(page.getByRole('heading', { name: 'Ask VOC' })).toBeVisible({ timeout: 30000 });
  const desktopLayout = await page.locator('.voc-workspace').evaluate(element => ({
    columns: getComputedStyle(element).gridTemplateColumns.split(' ').length,
  }));
  expect(desktopLayout.columns).toBe(2);
  await page.getByLabel('Your question').fill('How many reviews are in the selected period?');
  await page.getByRole('button', { name: 'Ask VOC', exact: true }).click();
  const answer = page.locator('.voc-assistant-reply').last();
  await expect(answer).toContainText(/There are \d+ reviews from \d{4}-\d{2}-\d{2} to \d{4}-\d{2}-\d{2} \(sample size \d+\)/, { timeout: 15000 });
  await expect(answer.locator('summary')).toContainText('Dashboard metrics');
  const screen = requests[0].screen;
  expect(screen.page).toBe('overview');
  expect(screen.filters.date_from).toBe('2023-06-09');
  expect(screen.filters.date_to).toBe('2023-09-06');
  expect(screen.chart).toEqual({ metric: 'volume', interval: 'week', split_by_topic: false,
    insight_view: 'topic-frequency' });
  await answer.locator('.voc-assistant-source summary').click();
  await expect(answer.locator('.voc-assistant-source-data')).toContainText('sample_size');
  await expect(answer.locator('.voc-assistant-source-data')).toContainText(screen.filters.date_from);
});

test('Ask VOC opens a larger pop-up and keeps the conversation when it closes', async ({ page }) => {
  await page.route('**/api/voc/assistant', route => route.fulfill({
    status: 200, contentType: 'application/json', body: JSON.stringify({
      answer: 'There are 13 reviews in the selected period.', answer_kind: 'answer', citations: [],
      navigation: null, date_filter: null, chart: null,
    }),
  }));
  await page.goto(`${root}/?view=voc-login&voc_return_page=overview`);
  await page.getByLabel('Staff key').fill(staffKey);
  await page.getByRole('button', { name: 'Open Customer Insights' }).click();
  await page.getByRole('button', { name: 'Open full chat' }).click();
  const dialog = page.getByRole('dialog', { name: 'Ask VOC' });
  await expect(dialog).toBeVisible();
  const size = await dialog.evaluate(element => {
    const bounds = element.getBoundingClientRect();
    return { width: bounds.width, height: bounds.height };
  });
  expect(size.width).toBeGreaterThan(700);
  expect(size.height).toBeGreaterThan(500);
  const question = dialog.getByLabel('Your question');
  await expect(question).toBeFocused();
  await question.fill('How many reviews are in the selected period?');
  await dialog.getByRole('button', { name: 'Ask VOC', exact: true }).click();
  await expect(dialog.locator('.voc-assistant-reply').last()).toContainText('There are 13 reviews');
  await dialog.getByRole('button', { name: 'Close full chat' }).click();
  await expect(dialog).not.toBeVisible();
  await expect(page.locator('.voc-assistant-reply').last()).toContainText('There are 13 reviews');
  await expect(page.getByRole('button', { name: 'Open full chat' })).toBeFocused();
});

test('Ask VOC renders an agent-selected 2D chart in an isolated frame', async ({ page }) => {
  const requests = [];
  page.on('request', request => requests.push(request.url()));
  const chartReply = script => ({
    answer: 'Here is a chart of the selected review data.', answer_kind: 'answer',
    citations: [{ id: 'E1', kind: 'analytics', label: 'Ask VOC chart data',
      source: 'VOC aggregate analytics · Amazon Reviews 2023 extract', sample_size: 13,
      period: { date_from: '2024-01-01', date_to: '2024-01-10' },
      details: { chart_data: { current_sample_size: 13 } } }],
    navigation: null, date_filter: null,
    chart: { title: 'Selected review counts', script, evidence_id: 'E1',
      data: { current_sample_size: 13 } },
  });
  await page.route('**/api/voc/assistant', route => route.fulfill({
    status: 200, contentType: 'application/json', body: JSON.stringify(chartReply(
      "try { fetch('https://attacker.invalid'); } catch (error) {} try { ctx.canvas.width = 999999; } catch (error) {} ctx.fillStyle = '#bb6a22'; ctx.fillRect(20, 20, 120, 60); ctx.fillStyle = '#171815'; ctx.fillText(String(data.current_sample_size), 20, 110);",
    )),
  }));
  await page.goto(`${root}/?view=voc-login&voc_return_page=overview`);
  await page.getByLabel('Staff key').fill(staffKey);
  await page.getByRole('button', { name: 'Open Customer Insights' }).click();
  await page.getByLabel('Your question').fill('Draw a chart of the selected reviews.');
  await page.getByRole('button', { name: 'Ask VOC', exact: true }).click();
  const answer = page.locator('.voc-assistant-reply').last();
  const chart = answer.getByRole('region', { name: 'Generated chart: Selected review counts' });
  await expect(chart.getByRole('heading', { name: 'Selected review counts' })).toBeVisible();
  await expect(chart.locator('iframe')).toHaveAttribute('sandbox', 'allow-scripts');
  await expect(chart.getByRole('status')).toHaveText('Chart rendered.');
  await expect(page.frameLocator('iframe[title="Generated chart: Selected review counts"]').locator('canvas')).toBeVisible();
  const canvas = page.frameLocator('iframe[title="Generated chart: Selected review counts"]').locator('canvas');
  await expect(canvas).toHaveAttribute('width', '960');
  const renderedPixel = await canvas.evaluate(element => Array.from(
    element.getContext('2d').getImageData(30, 30, 1, 1).data,
  ));
  expect(renderedPixel).toEqual([187, 106, 34, 255]);
  await chart.getByText('View generated chart script').click();
  await expect(chart.locator('pre')).toContainText('fillRect');
  await expect(answer.locator('.voc-assistant-source summary')).toContainText('Ask VOC chart data');
  expect(requests.some(url => url.startsWith('https://attacker.invalid'))).toBe(false);
});

test('Ask VOC reports a chart script that draws no visible marks', async ({ page }) => {
  await page.route('**/api/voc/assistant', route => route.fulfill({
    status: 200, contentType: 'application/json', body: JSON.stringify({
      answer: 'This chart uses the selected review data.', answer_kind: 'answer',
      citations: [{ id: 'E1', kind: 'analytics', label: 'Ask VOC chart data',
        source: 'VOC aggregate analytics · Amazon Reviews 2023 extract', sample_size: 13,
        period: { date_from: '2024-01-01', date_to: '2024-01-10' }, details: { chart_data: {} } }],
      navigation: null, date_filter: null,
      chart: { title: 'Blank chart', script: 'ctx.clearRect(0, 0, width, height);', evidence_id: 'E1', data: {} },
    }),
  }));
  await page.goto(`${root}/?view=voc-login&voc_return_page=overview`);
  await page.getByLabel('Staff key').fill(staffKey);
  await page.getByRole('button', { name: 'Open Customer Insights' }).click();
  await page.getByLabel('Your question').fill('Draw a chart of the selected reviews.');
  await page.getByRole('button', { name: 'Ask VOC', exact: true }).click();
  const chart = page.getByRole('region', { name: 'Generated chart: Blank chart' });
  await expect(chart.getByRole('status')).toHaveText('Chart could not be rendered.');
  await expect(chart.getByRole('alert')).toHaveText('The chart script produced no visible marks.');
});

test('Ask VOC stops generated chart scripts that exceed the execution time limit', async ({ page }) => {
  await page.route('**/api/voc/assistant', route => route.fulfill({
    status: 200, contentType: 'application/json', body: JSON.stringify({
      answer: 'This chart uses the selected review data.', answer_kind: 'answer',
      citations: [{ id: 'E1', kind: 'analytics', label: 'Ask VOC chart data',
        source: 'VOC aggregate analytics · Amazon Reviews 2023 extract', sample_size: 13,
        period: { date_from: '2024-01-01', date_to: '2024-01-10' }, details: { chart_data: {} } }],
      navigation: null, date_filter: null,
      chart: { title: 'Bounded chart', script: 'while (true) {}', evidence_id: 'E1', data: {} },
    }),
  }));
  await page.goto(`${root}/?view=voc-login&voc_return_page=overview`);
  await page.getByLabel('Staff key').fill(staffKey);
  await page.getByRole('button', { name: 'Open Customer Insights' }).click();
  await page.getByLabel('Your question').fill('Draw a chart of the selected reviews.');
  await page.getByRole('button', { name: 'Ask VOC', exact: true }).click();
  const chart = page.getByRole('region', { name: 'Generated chart: Bounded chart' });
  await expect(chart.getByRole('status')).toHaveText('Chart could not be rendered.');
  await expect(chart.getByRole('alert')).toHaveText('The chart script exceeded its time limit.');
  await expect(page.frameLocator('iframe[title="Generated chart: Bounded chart"]').locator('canvas'))
    .toHaveAttribute('width', '960');
});

test('Ask VOC applies an explicitly requested date range and refreshes dashboard filters', async ({ page }) => {
  await page.goto(`${root}/?view=voc-login&voc_return_page=overview&date_from=2023-06-09&date_to=2023-09-06`);
  await page.getByLabel('Staff key').fill(staffKey);
  await page.getByRole('button', { name: 'Open Customer Insights' }).click();
  await expect(page.getByRole('heading', { name: 'Ask VOC' })).toBeVisible();
  await page.getByLabel('Your question').fill('Set the dashboard to 2022 and compare the period.');
  await page.getByRole('button', { name: 'Ask VOC', exact: true }).click();
  const answer = page.locator('.voc-assistant-reply').last();
  await expect(answer).toContainText('I set the dashboard date range to 2022-01-01 through 2022-12-01', { timeout: 15000 });
  await expect(page.getByLabel('Date from')).toHaveValue('2022-01-01');
  await expect(page.getByLabel('Date to')).toHaveValue('2022-12-01');
  const address = new URL(page.url());
  expect(address.searchParams.get('date_from')).toBe('2022-01-01');
  expect(address.searchParams.get('date_to')).toBe('2022-12-01');
});

test('Ask VOC suggests navigation but waits for the staff click', async ({ page }) => {
  await page.goto(`${root}/?view=voc-login&voc_return_page=overview&date_from=2023-06-09&date_to=2023-09-06`);
  await page.getByLabel('Staff key').fill(staffKey);
  await page.getByRole('button', { name: 'Open Customer Insights' }).click();
  await expect(page.getByRole('heading', { name: 'Ask VOC' })).toBeVisible();
  await page.getByLabel('Your question').fill('Open a product investigation.');
  await page.getByRole('button', { name: 'Ask VOC', exact: true }).click();
  const answer = page.locator('.voc-assistant-reply').last();
  await expect(answer).toContainText('This product has a review-period summary.', { timeout: 15000 });
  const navigation = answer.getByRole('button', { name: 'Open product investigation' });
  await expect(navigation).toBeVisible();
  const before = new URL(page.url());
  expect(before.searchParams.get('voc_page')).toBe('overview');
  await navigation.click();
  const productId = new URL(page.url()).searchParams.get('product_id');
  expect(productId).toMatch(/^[A-Z0-9]{10}$/);
  await expect(page.getByText(`ASIN ${productId}`)).toBeVisible();
  const after = new URL(page.url());
  expect(after.searchParams.get('voc_page')).toBe('product');
  expect(after.searchParams.get('date_from')).toBe('2023-06-09');
  expect(after.searchParams.get('date_to')).toBe('2023-09-06');
});
