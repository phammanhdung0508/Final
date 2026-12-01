import { expect, test } from '@playwright/test';

const root = process.env.FRETLINE_TEST_URL;
const ids = ['B0C4CJND96', 'B0CBSSQ6RC', 'B08XL4NHL3', 'B09MK4X8YN'];
test.skip(!root, 'Start the demo with a separate test state database and set FRETLINE_TEST_URL.');

test('searches, compares exact guitars, cites reviews, and restores on reload', async ({ page }, testInfo) => {
  const external = [];
  page.on('request', request => { if (request.url().startsWith('http') && new URL(request.url()).origin !== new URL(root).origin) external.push(request.url()); });
  await page.goto(root);
  await page.getByRole('button', {name:'Help me choose', exact:true}).first().click();
  await page.getByLabel('Describe the guitar you want').fill('First guitar for my 12-year-old. About $250 total. They want to play rock.');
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
  await expect(page.getByText('Reviews may cover other versions of this guitar.',{exact:false})).toBeVisible();
  await expect(page.locator('article.review')).toHaveCount(1);
  await expect(page.getByRole('navigation',{name:'Review pages'})).toHaveCount(0);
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

test('handles vague budget, exact guitar model, and assistant offline', async ({ page }) => {
  await page.goto(`${root}/?view=shortlist&hand=any&model=IYV+IP-350`);
  await expect(page.getByRole('heading',{name:'Model search'})).toBeVisible();
  await expect(page.locator(`[data-asin=${ids[1]}]`)).toBeVisible();
  await expect(page.getByRole('button',{name:'Compare 0 guitars'})).toBeDisabled();
  await page.getByRole('button',{name:'Ask the assistant'}).click();
  await expect(page.getByText(/Assistant offline/)).toBeVisible();
  await page.getByRole('button',{name:'Edit filters'}).click();
  await page.getByLabel('Describe the guitar you want').fill('Cheap guitar');
  await page.getByRole('button',{name:'Find guitars',exact:true}).click();
  await expect(page.getByRole('button',{name:'Up to $250.00 total',exact:true})).toBeVisible();
});

test('home introduces the store without replacing catalog or guitar guide navigation', async ({ page }) => {
  await page.setViewportSize({width:390, height:844});
  await page.route('**/api/photos/B0CJZL8TB8', route => route.fulfill({status:404}));
  await page.goto(root);
  await page.keyboard.press('Tab');
  await expect(page.getByRole('link',{name:'Skip to content'})).toBeFocused();
  await page.keyboard.press('Enter');
  await expect(page.getByRole('main')).toBeFocused();
  const home = page.getByRole('region',{name:'Musical instruments'});
  await expect(home.getByText('No photo available')).toBeVisible();
  await home.getByRole('navigation',{name:'Categories'}).getByRole('link',{name:'Keys & MIDI'}).click();
  const categories = page.getByRole('region',{name:'Shop by category'});
  await categories.getByRole('button',{name:'Keys & MIDI'}).click();
  await expect(page.getByLabel('Category',{exact:true})).toHaveValue('Keyboards & MIDI');
  await expect(page.getByText('6,180 listings')).toBeVisible();
  await expect(page.getByRole('heading',{name:'Browse listings'})).toBeFocused();
  await expect(home).toHaveCount(0);
  await page.goBack();
  await expect(home).toBeVisible();
  const guide = page.getByRole('region',{name:'Choose an electric guitar'});
  await guide.getByText('Can I filter for a left-handed guitar?',{exact:true}).click();
  await expect(guide.getByText('Yes. Choose left-handed in the guide to see qualifying guitars.')).toBeVisible();
  await guide.getByRole('button',{name:'Open the guitar guide'}).click();
  await expect(page.getByLabel('Describe the guitar you want')).toBeVisible();
  await expect(page.getByRole('main')).toBeFocused();
});

async function openGuitarFromCatalog(page, id) {
  await page.getByLabel('Search the catalog').fill(id);
  await page.getByRole('button',{name:'Search',exact:true}).click();
  await page.locator(`[data-asin=${id}] h3 button`).click();
}

test('browses the full music catalog by category and opens a non-guitar search result', async ({ page }) => {
  await page.goto(root);
  const cards = page.locator('section[aria-labelledby="catalog-results"] article[data-asin]');
  const pagination = page.getByRole('navigation',{name:'Catalog pages'});
  await expect(page.getByRole('heading',{name:'Musical instruments',exact:true})).toBeVisible();
  await expect(page.getByText('213,593 listings')).toBeVisible();
  await expect(cards).toHaveCount(24);
  await expect(page.getByText('2023 listing price')).toHaveCount(0);
  await expect(page.getByText('Photo from the 2023 listing')).toHaveCount(0);
  const sourceNote = page.getByText(/Prices use USD for the demo/);
  await expect(sourceNote).toBeHidden();
  await page.getByText('About this catalog',{exact:true}).click();
  await expect(sourceNote).toBeVisible();
  await page.getByText('About this catalog',{exact:true}).click();
  await expect(sourceNote).toBeHidden();
  await page.getByLabel('Category',{exact:true}).selectOption('Drums & Percussion');
  await expect(page.getByText('14,530 listings')).toBeVisible();
  await expect(cards).toHaveCount(24);
  const first = await cards.first().getAttribute('data-asin');
  await pagination.getByRole('button',{name:'Next page'}).click();
  await expect(pagination).toContainText('Page 2 of');
  await expect(cards).toHaveCount(24);
  await expect(cards.first()).not.toHaveAttribute('data-asin', first);
  await page.reload();
  await expect(pagination).toContainText('Page 2 of');
  await expect(page.getByLabel('Category',{exact:true})).toHaveValue('Drums & Percussion');
  await page.getByLabel('Search the catalog').fill('Shure SM7B');
  await page.getByRole('button',{name:'Search',exact:true}).click();
  await expect(page.getByRole('heading',{name:'Search results for "Shure SM7B"'})).toBeVisible();
  const result = cards.first().getByRole('button',{name:/SM7B/i});
  await expect(result).toBeVisible();
  const title = (await result.textContent()).trim();
  await result.click();
  await expect(page.getByRole('heading',{name:title,exact:true})).toBeVisible();
  await expect(page.getByText('Only guitars in the guitar guide can go in the demo cart.')).toBeVisible();
  await expect(page.getByRole('button',{name:'Add to cart'})).toHaveCount(0);
  await page.goBack();
  await expect(result).toBeVisible();
});

test('product gallery switches photos by keyboard without loading full photos on Browse', async ({ page }) => {
  const id = 'B0B89ZSYS7';
  const image = Buffer.from('iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+jH7sAAAAASUVORK5CYII=', 'base64');
  const requests = [];
  page.on('request', req => requests.push(req.url()));
  await page.route('**/gallery-test/*.png', route => route.fulfill({contentType:'image/png', body:image}));
  await page.route(`**/api/photo-gallery/${id}`, route => route.fulfill({json:[
    {src:'/gallery-test/front.png', thumb:'/gallery-test/front-thumb.png'},
    {src:'/gallery-test/back.png', thumb:'/gallery-test/back-thumb.png'},
  ]}));
  await page.goto(`${root}/?view=browse&q=${id}`);
  const result = page.locator(`article[data-asin="${id}"] button`);
  await expect(result).toBeVisible();
  expect(requests.some(url => url.includes('/api/photo-gallery/'))).toBe(false);
  await result.click();
  const photos = page.getByRole('region',{name:'Product photos'});
  await expect(photos.getByText('Photo 1 of 2')).toBeVisible();
  expect(requests.some(url => url.endsWith('/gallery-test/back.png'))).toBe(false);
  const next = photos.getByRole('button',{name:'Show photo 2'});
  await next.focus();
  await next.press('Enter');
  await expect(next).toHaveAttribute('aria-pressed','true');
  await expect(photos.getByText('Photo 2 of 2')).toBeVisible();
  await expect(photos.getByRole('img',{name:/photo 2$/})).toHaveAttribute('src','/gallery-test/back.png');
});

test('shows listing specs and uses only reviews from the non-guitar listing', async ({ page }) => {
  await page.goto(`${root}/?view=listing&product=B0B89ZSYS7`);
  const specs = page.getByRole('region', {name:'Specs'});
  await expect(specs.getByRole('row',{name:/Brand Shure/})).toBeVisible();
  await expect(page.getByText('No archived reviews for this listing.')).toBeVisible();
  await page.goto(`${root}/?view=listing&product=B003LPTAYI`);
  const buyer = page.getByRole('region',{name:'Buyer reviews'});
  await expect(buyer.locator('article.review')).toHaveCount(5);
  await buyer.getByRole('button',{name:'Page 2',exact:true}).click();
  await expect(buyer.getByRole('button',{name:'Page 2',exact:true})).toHaveAttribute('aria-current','page');
  await expect(buyer.locator('article.review')).toHaveCount(5);
});

test('never shows reviews for the previous guitar while the next reviews load', async ({ page }) => {
  await page.goto(`${root}/?view=product&product=${ids[3]}`);
  await expect(page.locator('article.review').first()).toBeVisible();
  let release;
  const pending = new Promise(resolve=>{release=resolve});
  await page.route(`**/api/products/${ids[1]}/reviews?*`, async route=>{await pending;await route.continue();});
  try {
    await openGuitarFromCatalog(page, ids[1]);
    await expect(page.getByRole('heading',{name:/IYV.*IP-350/})).toBeVisible();
    await expect(page.locator('article.review')).toHaveCount(0,{timeout:800});
  } finally { release(); }
  await expect(page.locator('article.review').first()).toBeVisible();
});

test('replaces reviews on page changes and resets to page 1 when filtering', async ({ page }) => {
  await page.goto(`${root}/?view=product&product=${ids[3]}`);
  const reviews = page.locator('article.review');
  const pages = page.getByRole('navigation',{name:'Review pages'});
  await expect(reviews).toHaveCount(5);
  await expect(pages.getByRole('button',{name:'Page 1',exact:true})).toHaveAttribute('aria-current','page');
  const first = await reviews.allTextContents();
  await pages.getByRole('button',{name:'Page 2',exact:true}).click();
  await expect(page.getByRole('heading',{name:'Buyer reviews'})).toBeFocused();
  await expect(reviews).toHaveCount(5);
  await expect(pages.getByRole('button',{name:'Page 2',exact:true})).toHaveAttribute('aria-current','page');
  expect(await reviews.allTextContents()).not.toEqual(first);
  await page.getByRole('group',{name:'Filter reviews by stars'}).getByRole('button',{name:/^5 stars/}).click();
  await expect(reviews).toHaveCount(5);
  await expect(pages.getByRole('button',{name:'Page 1',exact:true})).toHaveAttribute('aria-current','page');
  expect((await reviews.locator('strong').allTextContents()).every(text => text.startsWith('5 stars'))).toBe(true);
});

test('ignores a pending review page after opening another guitar', async ({ page }) => {
  await page.goto(`${root}/?view=product&product=${ids[3]}`);
  const next = page.getByRole('button',{name:'Page 2',exact:true});
  await expect(next).toBeVisible();
  let release;
  const blocked = new Promise(resolve=>{release=resolve});
  await page.route(`**/api/products/${ids[3]}/reviews?page=2`, async route=>{await blocked;await route.continue();});
  const stale = page.waitForResponse(r=>r.url().endsWith(`/api/products/${ids[3]}/reviews?page=2`));
  try {
    await next.click();
    await openGuitarFromCatalog(page, ids[1]);
    await expect(page.getByRole('heading',{name:/IYV.*IP-350/})).toBeVisible();
    await expect(page.locator('article.review')).toHaveCount(5);
    const reviews = await page.locator('article.review').allTextContents();
    release();
    await stale;
    await expect(page.locator('article.review')).toHaveCount(5);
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

test('shop pages fit the viewport and the comparison table scrolls on its own', async ({ page }) => {
  const noPageOverflow = async () => {
    expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(page.viewportSize().width);
  };
  for (const width of [320, 768, 1024, 1440]) {
    await page.setViewportSize({width, height:900});
    await page.goto(root);
    await expect(page.locator('article[data-asin]').first()).toBeVisible();
    await noPageOverflow();
    await page.goto(`${root}/?view=shortlist&budget=25000`);
    await expect(page.locator(`[data-asin=${ids[0]}]`)).toBeVisible();
    await noPageOverflow();
    if (width === 320) {
      await page.locator(`[data-asin=${ids[0]}]`).getByRole('checkbox').check();
      await page.locator(`[data-asin=${ids[3]}]`).getByRole('checkbox').check();
      await page.getByRole('button',{name:'Compare 2 guitars'}).click();
      const table = page.getByRole('region',{name:'Guitar comparison table'});
      await expect(table.getByRole('table')).toBeVisible();
      await noPageOverflow();
      expect(await table.evaluate(node => node.scrollWidth > node.clientWidth)).toBe(true);
    }
    await page.goto(`${root}/?view=product&product=${ids[3]}`);
    await expect(page.locator('article.review').first()).toBeVisible();
    await noPageOverflow();
  }
});
