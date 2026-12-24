"""English templates for the SYNTHETIC, self-authored seed set (tools/make_seed_set.py).

Invented lines, not real data. One template per line. Above `--` is training, below is
calibration: calibration uses different phrasings, never a training template.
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

SLOTS = {
    "name": ["R.", "Verma", "Kapoor", "Nair", "Das"],
    "org": ["Cyber Cell", "Customs Department", "Telecom Authority", "Narcotics Bureau"],
    "n": ["10", "20", "30", "45"],
    "amt": ["Rs 5,000", "Rs 25,000", "Rs 80,000", "Rs 2 lakh"],
    "upi": ["verify@dvtest", "desk@dvtest", "fees@dvtest"],
    "acct": ["SIMB0123456", "SIMB0654321", "SIMB0009871"],
    "phone": ["90000 01111", "90000 02222", "90000 03333"],
    "url": ["example.com/app", "example.com/help", "example.com/support"],
}
OPENERS = ["", "Sir, ", "Madam, ", "Listen, ", "Hello. "]

MOVES = {
    MV_AUTHORITY: """
I am Officer {name} calling from the {org}.
This is the {org} head office speaking.
You are talking to a senior inspector of the {org}.
I work as an investigating officer with the {org}.
My name is {name} and I am a government official.
We are calling on behalf of the {org}.
This is an official call from the regulator's office.
I am a certified advisor at a registered brokerage firm.
{name} here, deputy commissioner, {org}.
--
Speaking to you in my capacity as a {org} investigator.
You have reached the legal wing of the {org}.
I represent the reserve bank's enforcement team.
Allow me to introduce myself, I am the duty magistrate.
""",
    MV_ACCUSATION: """
A SIM card bought with your ID was used to cheat people.
Your name has come up in a money laundering case.
We seized a package sent by you that contained banned drugs.
Your bank account was used to move stolen funds.
There is a complaint registered against your mobile number.
You are a suspect in an identity fraud investigation.
Illegal advertisements were posted from your phone number.
Your identity documents are linked to a smuggling racket.
Our records show you received {amt} of criminal money.
--
A man we arrested says you sold him your bank account.
Passports found in your courier are not yours to send.
Your card details appear in a terror funding file.
You have been named as an accused by the complainant.
""",
    MV_THREAT: """
You will be taken into custody.
All your accounts will be frozen.
We will send the police to your house.
If you fail to comply, a criminal case will be filed against you.
Your SIM will be disconnected and your number blocked.
You could face seven years in prison for this.
Your passport will be cancelled permanently.
A penalty of {amt} will be imposed and your property seized.
Refuse and your name will be published as a criminal.
--
Officers are going to pick you up from your office.
Expect jail time unless this is cleared.
Your salary account is going to be locked for good.
We shall be forced to issue a non-bailable warrant.
""",
    MV_ISOLATE: """
Do not tell anyone about this conversation.
Keep this secret from your family.
You must not discuss this matter with your friends.
This case is classified, so do not mention it to your spouse.
Nobody at home should know what we are talking about.
If you share this with anyone, they will be implicated too.
Go to a separate room where no one can hear you.
Please keep this opportunity between the two of us.
Do not post about this in any group or tell relatives.
--
Your children must not find out about this.
This stays strictly private, not a word to colleagues.
Lock the door and do not let your wife listen.
The law forbids you from informing your parents.
""",
    MV_URGENCY: """
You must do this within {n} minutes.
There is very little time left, act immediately.
This has to be finished before 5 pm today.
The window closes in {n} minutes.
Do it right now, we cannot wait.
Today is the last day to complete this.
Hurry, only a few slots are left for tonight.
Respond at once, the clock is running.
You have until midnight and not a minute more.
--
No delays, this needs to happen this very hour.
The offer expires in {n} seconds.
Quickly, the deadline is almost over.
I can hold this for you only till this evening.
""",
    MV_PROOF_PROP: """
Look at this ID card, it shows my badge number.
I am sending you the arrest warrant with your name on it.
Here is the official letter with the court seal.
Check the screenshot of last week's profit from our members.
I have attached a copy of the case file.
Your complaint reference number is {n}917, note it down.
See this certificate proving our company is registered.
This photo shows the parcel with your name on the label.
Here is my badge number so you know this is genuine.
--
I have shared the FIR copy, open it and read your name.
Watch this video of a member withdrawing his earnings.
The stamped notice on your screen is from the court.
Take a look at our licence document.
""",
    MV_BLOCK_VERIFY: """
Stay on this call, you are not allowed to hang up.
Do not call your bank about this.
Do not visit the police station, everything is handled here.
Keep your camera on and do not switch off the phone.
There is no need to check this anywhere else.
Searching online will only damage the investigation.
If you cut the line we cannot help you any more.
Do not answer any other calls until we finish.
Do not ask the branch manager, he may be involved.
--
Remain connected and keep the video running all night.
You are not to contact the helpline to confirm this.
No need to verify with the company, trust what I say.
Put your other phone away and do not look anything up.
""",
    MV_REWARD: """
You will get a guaranteed return of thirty percent every month.
All your money will be refunded after verification.
Join today and double your investment.
Once you cooperate, your name will be removed from the case.
You have won a prize of {amt}.
Our members earn {amt} every week without any risk.
You will receive a clearance certificate and be free of all charges.
I can get you a loan waiver if you follow my steps.
Profit is assured, you cannot lose.
--
Your capital will grow five times in a month.
Help us and the court will close your file in your favour.
A cash bonus of {amt} is waiting for you.
We will make sure you get back every rupee.
""",
    MV_RAPPORT: """
Do not be afraid, I am on your side.
I can tell you are an honest person, I want to help you.
Think of me as your own son.
I understand how stressful this is, we will get through it together.
I treat all my members like family.
You can trust me completely, I have been in your position.
I am only telling you this because you seem like a good person.
Take a deep breath, I will not let anything happen to you.
We are friends now, ask me anything.
--
Honestly, you remind me of my own father.
I will personally stand by you through all of this.
I also started with nothing, so I know your worry.
Relax, you are in safe hands with me.
""",
    MV_HANDOFF: """
I am now transferring your call to my superior.
Please hold while I connect you to the investigating officer.
My senior will take over your case from here.
I will add you to the chat with our chief analyst.
Now you will speak with the deputy commissioner.
Let me pass you to our verification department head.
Our finance manager will message you next.
I am forwarding your file to the CBI team, they will talk to you.
{name} sir will handle the rest of this matter.
--
The next person on the line is the public prosecutor.
I am putting you through to my boss.
From tomorrow my assistant coordinator takes charge of you.
Kindly wait, the senior official is joining the video now.
""",
    MV_INSTALL: """
Download this app from the link {url}.
Share your screen with me so I can guide you.
Install the remote support tool I just sent.
Click this link and add our trading application.
Open {url} and install the file on your phone.
Turn on screen sharing in the meeting.
Please install the APK I sent on your chat.
Give me remote access to your phone using this app.
Scan this code to download our investment platform.
--
Set up the assistance software from {url}.
Let me see your screen, press the share button.
Sideload our secure app and allow all permissions.
You need to add this desktop tool so I can control it.
""",
    MV_PAYMENT: """
Send {amt} to {upi} now.
Transfer your savings to account {acct} for verification.
Pay a security deposit of {amt} to proceed.
Tell me your card number and the OTP.
You have to pay the processing fee to {upi}.
Deposit {amt} into the account I am sending.
Share your net banking password with me.
Approve the collect request from {upi}.
Send the money to {phone} on your payment app.
--
Remit {amt} to our escrow account {acct}.
Read out the six digit code you just received.
A registration charge of {amt} must be paid to start.
Move the balance to this safe account {acct}.
""",
}
