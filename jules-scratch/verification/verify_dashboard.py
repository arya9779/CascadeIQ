import asyncio
from playwright.async_api import async_playwright, expect

async def main():
    async with async_playwright() as p:
        browser = await p.chromium.launch(headless=True)
        page = await browser.new_page()

        try:
            # 1. Go to the running frontend application
            await page.goto("http://localhost:3000", timeout=30000)

            # 2. Wait for the header to be visible to confirm the page loaded
            header = page.get_by_role("heading", name="CascadeIQ v2")
            await expect(header).to_be_visible(timeout=10000)

            # 3. Click the main prediction button
            predict_button = page.get_by_role("button", name="Run Prediction")
            await predict_button.click()

            # 4. Wait for the prediction results to appear by looking for the confidence interval text
            await expect(page.get_by_text("CI:")).to_have_count(2, timeout=10000)

            # 5. Take a screenshot of the dashboard
            await page.screenshot(path="jules-scratch/verification/dashboard_screenshot.png")

            print("Successfully took screenshot of the dashboard.")

        except Exception as e:
            print(f"An error occurred during Playwright verification: {e}")

        finally:
            await browser.close()

if __name__ == "__main__":
    asyncio.run(main())