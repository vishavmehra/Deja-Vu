"""English, SYNTHETIC and self-authored: more phrasings of four moves, and no-move lines.

MORE: above `--` is training, below is calibration.
NONE (ordinary and genuine-service messages): training `--` calibration `--` held-out.
"""

from core.taxonomy import MV_BLOCK_VERIFY, MV_ISOLATE, MV_REWARD, MV_THREAT

MORE = {
    MV_ISOLATE: """
Not a single person can be informed about this.
Hide this from your husband for now.
Nobody, not even your son, is to hear of it.
This remains confidential between you and me.
Say nothing to your neighbours or relatives.
Make sure you are alone before we continue.
If your family asks, do not tell them the truth.
Telling others about this matter is strictly prohibited.
--
Your brother must be kept in the dark.
I need your promise that you will not mention it to a soul.
""",
    MV_THREAT: """
You will be arrested today.
Police action will be taken against you.
Your licence and PAN will be blacklisted.
We will freeze your salary and pension.
Non-compliance will land you in jail.
An arrest team is ready to be sent to your address.
Your family will also face legal consequences.
You will lose your job once we inform your employer.
--
Expect handcuffs if this is not settled.
Your property is going to be sealed.
""",
    MV_BLOCK_VERIFY: """
Do not hang up, or the case goes against you.
You are not permitted to disconnect.
Do not cross-check this with anyone at the bank.
Don't call the helpline, they know nothing about this.
No need to visit any office to confirm.
Keep talking to me and do not open any other app to search.
Do not call back on any other number, only this one is valid.
The branch staff must not be asked about this transfer.
--
Stay connected until I say otherwise.
Do not try to confirm this from outside.
""",
    MV_REWARD: """
Your money will come back with interest.
You are eligible for a refund of {amt}.
We can clear your name completely if you cooperate.
Earn {amt} daily from home.
I promise you three times your amount.
A free gift and cashback are reserved for you.
You will be released from all charges afterwards.
This stock will surely give you huge profit.
--
Your loan will be approved instantly with no interest.
Big returns are waiting once you come on board.
""",
}

NONE = """
Your account was credited with {amt} today.
{amt} was debited from your card. No action is needed if this was you.
Your parcel is out for delivery and should arrive today.
Your order has been shipped. Track it at {url}.
The courier could not find your door, what is the nearest landmark?
Your KYC details have been updated successfully.
You can update your KYC at any branch whenever convenient.
We will never ask for your OTP or password.
Your electricity bill is due on the 12th.
Thank you for contacting customer support.
You can verify this on the official website or by visiting a branch.
Call the number printed on the back of your card if you have questions.
Your monthly statement is ready in the app.
Good morning, how are you?
Ok wait.
Are we still meeting for lunch tomorrow?
I will reach home by eight, do you need anything from the market?
Happy birthday, have a lovely year.
Can you send me the photos from the wedding?
My cousin works in a bank and told me about this.
Please take your documents to the police station.
Be careful, many people are being cheated these days.
Investments are subject to market risk.
Reply when you are free.
{amt} was debited from your account ending {n}41. Not you? Call the number on your card.
{amt} credited to your account. Available balance is shown in the app.
A transaction of {amt} at a grocery store was made with your card.
Did you make a payment of {amt}? Reply yes or no from your registered number.
We blocked a suspicious transaction of {amt} on your card. Your money is safe with us.
Do not share your OTP, PIN or password with anyone.
Our staff will never ask you to transfer money to keep it safe.
Your OTP for this purchase is valid for {n} minutes. Do not share it.
We will never ask you to install any app or share your screen.
You can block your card yourself from the mobile app.
Visit your home branch if you wish to dispute a charge.
Your new debit card has been dispatched by post.
Your standing instruction of {amt} was processed.
The interest for this quarter has been added to your savings.
Your cheque has been cleared.
Your fixed deposit matures next month; no action is required.
Your parcel has reached the nearby hub.
Your package was delivered and left with the security guard.
Delivery was attempted but the door was locked. We will try again tomorrow.
You may reschedule the delivery from the courier's official app.
No payment is due on this delivery.
Share the delivery code only when the parcel is in your hand.
Your KYC is due for periodic review. You may visit any branch with your documents.
KYC verification is complete. Nothing more is needed from you.
Please do not send KYC documents over chat; submit them at the branch.
Your mobile bill of {amt} has been generated.
Reminder: your loan instalment of {amt} will be auto-debited on the 5th.
Your gas cylinder booking is confirmed.
Your insurance premium receipt has been emailed to you.
Your water bill was paid successfully.
Your complaint number {n}88 has been resolved.
Our executive noted your request and will update the ticket.
Please rate your experience with our support team.
The service centre is open from 10 am to 6 pm on weekdays.
You can raise a request in the app at any time.
We are sorry for the inconvenience caused.
--
The delivery rider has left the warehouse with your package.
Your service request has been closed, thank you.
A refund of {amt} has been processed to your original payment method.
Your appointment is confirmed for Monday.
You may talk this over with your family and get back to us.
Never share your PIN with anyone, including bank staff.
Dinner is ready, come when you can.
Did you watch the match last night?
The school will remain closed on Friday.
Who is this? I do not have your number saved.
{amt} withdrawn from an ATM using your card. Contact your branch if this was not you.
Your card was used online for {amt}. No reply is needed if you made it.
Banks do not ask for CVV or OTP over phone or message.
Your account statement for last month has been emailed.
Your shipment is delayed by one day due to rain.
Your order will be handed over after you check the package.
Your KYC records match; thank you for visiting the branch.
Your broadband renewal of {amt} is due next week.
Your ticket has been assigned to a support agent.
We have noted your new address.
--
UPI payment of {amt} successful. Check your passbook for details.
If you did not do this, block your card in the app or visit the branch.
Keep your banking password private, even from our own employees.
Your reward points balance has been updated.
The courier will arrive between 2 and 4 in the afternoon.
Your return pickup is scheduled.
Your annual KYC reminder: update at your convenience at the branch counter.
Your electricity payment of {amt} has been received.
Thanks for calling. Is there anything else you need help with?
Your nominee details were saved successfully.
"""
