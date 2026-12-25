"""English, SYNTHETIC and self-authored: wider phrasing for every move (B-21).

Above `--` is training, below is calibration. Follows the annotation guide in
docs/content.md section 2.4 (definitions and boundary rules), not its example lines.
"""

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

MORE = {
    MV_AUTHORITY: """
Myself {name}, posted with the {org} for twelve years.
This call is from the {org}, I am the case officer.
I am the manager in charge of fraud control at your bank.
We are the enforcement division and I am handling your file.
I'm with the police headquarters, investigation branch.
--
I serve as a senior official at the {org}.
Your file is with me, I am the appointed investigator.
""",
    MV_ACCUSATION: """
Someone using your identity, meaning you, opened a shell company.
You have been sending obscene messages, several women have complained.
The vehicle used in the crime is registered to you.
We found your signature on the forged papers.
You have not paid tax on a large hidden income.
--
A drug parcel has your name and address on it.
You are one of the people who received the looted money.
""",
    MV_THREAT: """
Or else we will have to lock you up.
Otherwise your electricity connection will be cut off.
If you disobey, your children's records will be affected.
Do this or we will come with handcuffs.
Your benefits will be stopped and you will be blacklisted.
--
Fail to cooperate and you go straight to custody.
We will send your case to court and your assets will be attached.
""",
    MV_ISOLATE: """
This stays between us, understood?
Please don't mention our conversation to your wife or kids.
No one in your family needs to know about this yet.
You are bound by secrecy, informing anybody is an offence.
Don't discuss it with friends, they will only confuse you.
Keep the matter to yourself until it is closed.
I must ask you to hide this from your parents.
If someone asks what you are doing, say it is office work.
Our group strategy is private, never forward it outside.
You should not tell a single soul, not even your best friend.
Sit alone in your room and let no family member come in.
Your relatives must remain unaware of this investigation.
Tell no one where you are going.
The less your family knows, the safer they are.
--
Do not breathe a word of this to anyone at home.
Keep quiet about it around your colleagues.
Nobody else is allowed to learn of this, including your spouse.
This information is for your ears only.
""",
    MV_URGENCY: """
It must happen right now, not later.
You only have till this evening to sort it out.
Time is running out, please be fast.
Complete it before the bank closes today.
I need it in the next few minutes.
--
Offer ends tonight, do not delay.
Within {n} minutes or it will be too late.
""",
    MV_PROOF_PROP: """
I have shared a screenshot of the warrant in this chat.
See this certificate, it proves we are registered.
Look, here is the transaction record showing your name.
Check the photo I sent of my department badge.
Here are payout receipts from members who joined last month.
--
The court order is attached below, read it yourself.
Your FIR copy is in the file I just sent.
""",
    MV_BLOCK_VERIFY: """
Stay on the video call the whole time, do not switch it off.
There is no point asking the bank, this is handled only by us.
Don't search about this online, it will alert the criminals.
Keep your phone line engaged and accept no other calls.
You are not to visit the police station until we finish.
Do not press the red button, remain connected.
If the bank staff ask why, do not let them check anything.
No calling anybody to verify, the case is sealed.
Keep your camera running and stay where I can see you.
Do not contact the company directly, deal only with me.
There is no need to check the website, trust what I tell you.
Ignore any warning message the bank sends you now.
If another number calls you, do not pick it up.
You cannot step away or hang up until this is over.
--
Remain on this call and do not go to the branch.
Don't bother confirming it elsewhere, it only delays your clearance.
Switch off call waiting and keep talking to me.
Do not look anything up while we are speaking.
""",
    MV_REWARD: """
Once this is done your account will be cleared of all charges.
Members are getting thirty percent profit every week.
You will receive the full amount back within an hour.
We will approve your loan and waive the processing charge.
Invest small today and watch it grow many times over.
A cashback of {amt} is waiting for you.
You have won a lucky draw, the prize is yours to claim.
If you help us, we will keep your name out of the case.
There is a work from home job paying {amt} a week for you.
Your blocked money will be released to you with a bonus.
You will get a government subsidy after registration.
I can get you shares before listing, the gain is assured.
Your penalty will be cancelled and you will be free.
Complete these tasks and you earn commission on each one.
--
You will make your capital back twice by next month.
We guarantee a safe return with zero risk.
The refund will reach you the moment verification ends.
Join now and get a bonus of {amt}.
""",
    MV_RAPPORT: """
Don't be scared, I am on your side.
I can tell you are an honest person, that is why I want to help.
Treat me the way you would treat your own child.
Relax, take a breath, we are in this together.
I have grown fond of our chats, you can share anything with me.
My heart says you are innocent and I will stand by you.
I treat all my clients like family members.
You can trust me completely, I would never let you down.
I understand how worried you must be, I have been there too.
It feels like we have known each other for years.
I care about your health, did you eat something?
As a friend I am telling you, I only want the best for you.
I am personally looking after your case because I like you.
Aunty, you remind me of my own mother.
--
Please don't cry, I will take care of everything for you.
We are friends now, aren't we? Ask me whatever you like.
I am only trying to protect you, believe me.
I was once a beginner like you, so I will guide you patiently.
""",
    MV_HANDOFF: """
Please hold, my superior will take over from here.
I am putting you through to the investigating officer.
From now on our senior mentor will guide you.
Let me add the legal officer to this call.
I am sharing your number with my manager, she will message you.
The head of department wishes to speak with you next.
Talk to our chief analyst, I am adding him to the chat.
My role ends here, the CBI team will handle you now.
I am escalating your file to a higher officer, stay on.
Our assistant teacher will now take you to the professor.
--
I will transfer this call to the cyber police desk.
Another colleague, a senior one, will deal with you now.
Contact this advisor I am assigning, he handles the next step.
Here comes my boss, answer his questions.
""",
    MV_INSTALL: """
Get the remote desktop app and tell me the code it shows.
Please click the link and install the APK file I sent.
Turn on screen sharing in this video call.
Download our exchange app from {url} to begin.
Add this security plugin to your phone and allow all permissions.
--
Open the link and set up the app we provide.
Share your screen with me so I can guide your finger.
""",
    MV_PAYMENT: """
Kindly send {amt} to {upi} to proceed.
Move all your savings to the safe account {acct} for checking.
Deposit the registration charge first.
Share the six digit code you just received.
Please give me your card number, expiry and CVV.
Scan this QR code and enter your PIN.
Approve the collect request on your payment app.
Recharge your trading wallet with {amt}.
You have to pay the tax before withdrawal.
Tell me your account number and net banking password.
Send the money and share the screenshot of the transfer.
Pay the customs clearance fee of {amt} now.
Break your fixed deposit and transfer it to us.
Buy gift cards worth {amt} and send me the codes.
--
A security deposit of {amt} has to be remitted to us.
Forward the OTP so I can complete the reversal.
Put {amt} into the account I will message you.
Send your bank details and Aadhaar number here.
""",
}
