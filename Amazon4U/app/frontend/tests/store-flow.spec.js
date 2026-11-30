import { expect, test } from '@playwright/test';

const root = process.env.FRETLINE_TEST_URL;
const ids = ['B0C4CJND96', 'B0CBSSQ6RC', 'B08XL4NHL3', 'B09MK4X8YN'];
test.skip(!root, 'Start the demo with a separate test state database and set FRETLINE_TEST_URL.');

test('searches, compares exact guitars, cites reviews, and restores on reload', async ({ page }, testInfo) => {
  const external = [];
  page.on('request', request => { if (request.url().startsWith('http') && new URL(request.url()).origin !== new URL(root).origin) external.push(request.url()); });
  await page.goto(root);
  await page.getByRole('button', {name:'Help me choose', exact:true}).first().click();
  await page.getByLabel('What are you looking for?').fill('First guitar for my 12-year-old. About $250 total. They want to play rock.');
  await page.getByRole('button',{name:'Find guitars',exact:true}).click();
  await expect(page.getByRole('heading',{name:'12 setups fit $250.00'})).toBeVisible();
  await expect(page.getByText('You said:')).toBeVisible();
  expect(await page.locator('article[data-asin]').evaluateAll(nodes=>nodes.map(node=>node.dataset.asin))).toEqual(ids);
  await page.screenshot({path:testInfo.outputPath('shortlist.png'),fullPage:true});
  await page.locator(`[data-asin=${ids[0]}]`).getByRole('checkbox').check();
  await page.locator(`[data-asin=${ids[3]}]`).getByRole('checkbox').check();
  await page.getByRole('button',{name:'Compare 2 guitars'}).click();
  const compareAddress = page.url();
  await expect(page.getByRole('heading',{name:'In short'})).toBeVisible();
  await expect(page.locator('thead th')).toHaveCount(3);
  await expect(page.getByText(/Lowest total:.*\$199\.99/)).toBeVisible();
  await page.screenshot({path:testInfo.outputPath('compare.png'),fullPage:true});
  await page.getByRole('button',{name:/Read archived review/}).first().click();
  await expect(page.getByText('Reviews may cover other variants.',{exact:false})).toBeVisible();
  await expect(page.locator('article.review')).toHaveCount(1);
  await page.goBack();
  await expect(page.getByRole('heading',{name:'In short'})).toBeVisible();
  await page.reload();
  expect(page.url()).toBe(compareAddress);
  await expect(page.locator('thead th')).toHaveCount(3);
  await page.getByRole('button',{name:'Add to cart',exact:true}).last().click();
  await expect(page.getByRole('dialog')).toContainText('This listing includes the amp and cable');
  await page.getByRole('button',{name:'View cart'}).click();
  await page.reload();
  await expect(page.getByText(/Quantity 1/)).toBeVisible();
  expect(external).toEqual([]);
});

test('handles vague budget, exact model, and assistant offline', async ({ page }) => {
  await page.goto(root);
  await page.getByLabel('Search by brand or model').fill('IYV IP-350');
  await page.getByRole('button',{name:'Search',exact:true}).click();
  await expect(page.getByRole('heading',{name:'Model search'})).toBeVisible();
  await expect(page.locator(`[data-asin=${ids[1]}]`)).toBeVisible();
  await expect(page.getByRole('button',{name:'Compare 0 guitars'})).toBeDisabled();
  await page.getByRole('button',{name:'Ask the assistant'}).click();
  await expect(page.getByText(/Assistant offline/)).toBeVisible();
  await page.getByRole('button',{name:'Edit filters'}).click();
  await page.getByLabel('What are you looking for?').fill('Cheap guitar');
  await page.getByRole('button',{name:'Find guitars',exact:true}).click();
  await expect(page.getByRole('button',{name:'Up to $250.00 total',exact:true})).toBeVisible();
});

test('never shows reviews for the previous guitar while the next reviews load', async ({ page }) => {
  await page.goto(`${root}/?view=product&product=${ids[3]}`);
  await expect(page.locator('article.review').first()).toBeVisible();
  let release;
  const pending = new Promise(resolve=>{release=resolve});
  await page.route(`**/api/products/${ids[1]}/reviews?*`, async route=>{await pending;await route.continue();});
  try {
    await page.getByRole('button',{name:'Browse',exact:true}).click();
    await page.locator(`[data-asin=${ids[1]}] h3 button`).click();
    await expect(page.getByRole('heading',{name:/IYV.*IP-350/})).toBeVisible();
    await expect(page.locator('article.review')).toHaveCount(0,{timeout:800});
  } finally { release(); }
  await expect(page.locator('article.review').first()).toBeVisible();
});

test('ignores a pending review page after opening another guitar', async ({ page }) => {
  await page.goto(`${root}/?view=product&product=${ids[3]}`);
  const next = page.getByRole('button',{name:'More reviews'});
  await expect(next).toBeVisible();
  let release;
  const blocked = new Promise(resolve=>{release=resolve});
  await page.route(`**/api/products/${ids[3]}/reviews?offset=20`, async route=>{await blocked;await route.continue();});
  const stale = page.waitForResponse(r=>r.url().endsWith(`/api/products/${ids[3]}/reviews?offset=20`));
  try {
    await next.click();
    await page.getByRole('button',{name:'Browse',exact:true}).click();
    await page.locator(`[data-asin=${ids[1]}] h3 button`).click();
    await expect(page.getByRole('heading',{name:/IYV.*IP-350/})).toBeVisible();
    await expect(page.locator('article.review')).toHaveCount(20);
    const reviews = await page.locator('article.review').allTextContents();
    release();
    await stale;
    await expect(page.locator('article.review')).toHaveCount(20);
    expect(await page.locator('article.review').allTextContents()).toEqual(reviews);
  } finally { release(); }
});

test('clears active model and goal without clearing budget', async ({ page }) => {
  await page.goto(`${root}/?view=shortlist&model=IYV+IP-350&goal=first+guitar&budget=25000`);
  await page.getByRole('button',{name:'Remove model filter'}).click();
  await page.getByRole('button',{name:'Remove goal tag'}).click();
  await expect(page.getByText('$250.00 total',{exact:true})).toBeVisible();
  expect(new URL(page.url()).searchParams.has('model')).toBe(false);
  expect(new URL(page.url()).searchParams.has('goal')).toBe(false);
});

test('shows no-match fixes and labels one-match alternatives', async ({ page }) => {
  await page.goto(`${root}/?view=shortlist&hand=left&brand=IYV`);
  await expect(page.getByRole('heading',{name:'No matching guitars'})).toBeVisible();
  await page.getByRole('button',{name:/^Any hand ·/}).click();
  await expect(page.getByText('Hand: any')).toBeVisible();
  await expect(page.locator(`[data-asin=${ids[1]}]`)).toBeVisible();
  await page.goto(`${root}/?view=shortlist&brand=Glen+Burton`);
  await expect(page.getByRole('heading',{name:'Close matches'})).toBeVisible();
  await expect(page.getByText('Does not match: Brand')).toHaveCount(3);
});
