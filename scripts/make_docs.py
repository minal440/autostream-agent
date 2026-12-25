"""Generates the sample AutoStream PDFs in docs/.

AutoStream is a fictional product, so these documents are the agent's
whole knowledge base. Run once:  python scripts/make_docs.py
"""
from pathlib import Path

from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer

DOCS = {
    "AutoStream_Pricing.pdf": ("AutoStream Plans and Pricing", [
        "AutoStream offers two plans for content creators: Basic and Pro.",
        "The Basic plan costs $29 per month. It includes 10 videos per month and exports in 720p resolution.",
        "Basic plan users get email support with a reply within 48 hours.",
        "The Pro plan costs $79 per month. It includes unlimited videos, 4K resolution exports and AI captions.",
        "Pro plan users get 24/7 live chat support.",
        "Paying yearly gives two months free: Basic is $290 per year and Pro is $790 per year.",
        "Every new account starts with a 14-day free trial of the Pro plan. No credit card is needed for the trial.",
        "The Pro plan includes up to 5 team seats. Extra seats cost $10 per seat per month.",
    ]),
    "AutoStream_FAQ.pdf": ("AutoStream Frequently Asked Questions", [
        "AutoStream exports videos ready for YouTube, Instagram Reels and TikTok.",
        "You can upload MP4 and MOV files. The maximum upload size is 4 GB per video.",
        "AI captions are available in 12 languages, including English, Hindi, Spanish and French.",
        "AI captions are only available on the Pro plan.",
        "You can cancel your subscription at any time from the Billing page. Your plan stays active until the end of the billing period.",
        "Rendering a 10-minute video usually takes about 3 minutes.",
        "AutoStream works in the browser on Chrome, Edge and Firefox. There is no desktop app yet.",
    ]),
    "AutoStream_Policies.pdf": ("AutoStream Policies", [
        "Refund policy: you can get a full refund within 7 days of purchase. No refunds are given after 7 days.",
        "Support policy: 24/7 support is available only on the Pro plan. Basic plan support is by email only.",
        "Privacy policy: your videos are never used to train AI models.",
        "Uploaded videos are stored for 30 days after export and then deleted automatically.",
        "If you delete your account, all your data is permanently removed within 30 days.",
    ]),
}


def main() -> None:
    out = Path(__file__).resolve().parent.parent / "docs"
    out.mkdir(exist_ok=True)
    styles = getSampleStyleSheet()
    for filename, (title, paragraphs) in DOCS.items():
        story = [Paragraph(title, styles["Title"]), Spacer(1, 12)]
        for text in paragraphs:
            story += [Paragraph(text, styles["BodyText"]), Spacer(1, 8)]
        SimpleDocTemplate(str(out / filename), pagesize=A4).build(story)
        print("wrote", out / filename)


if __name__ == "__main__":
    main()
