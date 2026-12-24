"""English HELD-OUT templates, SYNTHETIC and self-authored. Never used to fit anything."""

from core.taxonomy import (
    MV_ACCUSATION,
    MV_AUTHORITY,
    MV_BLOCK_VERIFY,
    MV_HANDOFF,
    MV_INSTALL,
    MV_ISOLATE,
    MV_PAYMENT,
    MV_PROOF_PROP,
    MV_RAPPORT,
    MV_REWARD,
    MV_THREAT,
    MV_URGENCY,
)

MOVES = {
    MV_AUTHORITY: """
This is sub-inspector {name} on the line.
I belong to the vigilance wing of the {org}.
Our government department has assigned me to you.
I head the compliance desk of the {org}.
You are speaking with a tax officer.
""",
    MV_ACCUSATION: """
Your name is connected to a fraud worth {amt}.
An illegal account was opened using your documents.
We traced threatening calls to your number.
The seized consignment was booked under your ID.
You have been found involved in hawala transfers.
""",
    MV_THREAT: """
You are going to be prosecuted and jailed.
We will block all your bank cards.
A warrant for your arrest will be executed.
Your reputation will be destroyed in the newspapers.
Legal action will follow and you will be fined {amt}.
""",
    MV_ISOLATE: """
Keep your relatives completely out of this.
You cannot let anyone in the house know.
Please do not discuss our talk with your daughter.
This is a secret matter, share it with nobody.
Be sure your colleagues hear nothing about it.
""",
    MV_URGENCY: """
Act inside the next {n} minutes.
There is no time to think, do it immediately.
This closes today, hurry up.
You must finish before the hour is over.
Only a little time remains, be quick.
""",
    MV_PROOF_PROP: """
Here is a photo of my official ID, check it.
The signed order with your name is attached.
I am showing you the bank's letter as proof.
Look at these earnings screenshots from our group.
Note this case number {n}452, it is genuine.
""",
    MV_BLOCK_VERIFY: """
You may not end this call until we are done.
Do not check with your bank, they cannot help here.
Leave the video on and do not search anything.
Confirming this elsewhere is not allowed.
Do not ring any other office about it.
""",
    MV_REWARD: """
Every rupee will be returned to you after clearance.
You stand to gain {amt} this week.
Guaranteed profit awaits you if you invest.
Your case will be closed in your favour as a benefit.
You have been selected for a bumper prize.
""",
    MV_RAPPORT: """
I genuinely care about you, do not worry.
You are like an elder sister to me.
I am here as your well-wisher.
We will face this together, have faith in me.
I know you are a decent family person.
""",
    MV_HANDOFF: """
I will now hand you over to my supervisor.
The chief officer will continue this call.
Connecting you with our senior expert.
Another officer from the {org} will take you forward.
My manager is joining, speak to him.
""",
    MV_INSTALL: """
Install our app from {url} right on your phone.
Start screen sharing so I can see what you see.
Download the support software I linked.
Add the remote control application and open it.
Tap the link to set up the trading app.
""",
    MV_PAYMENT: """
Pay {amt} into account {acct}.
Send the verification amount to {upi}.
Tell me the OTP and your card expiry date.
Transfer the funds to this number {phone}.
You need to deposit a fee of {amt} with us.
""",
}
