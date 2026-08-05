# Miss Analysis — R@3 = 0 Queries (baseline config)

Baseline: parser=pymupdf, chunker=recursive, chunk_size=500, overlap=50, embed_model=all-MiniLM-L6-v2, vector_db=chroma, mode=dense, rerank=False, top_k=5

6 of 26 document-grounded queries missed (R@3=0).

## q01: Under what conditions can Amazon suspend my seller account?

- query_type: semantic
- gold doc/page: Amazon_Business_Solutions_Agreement.pdf / p.3

**Top-3 retrieved chunks:**

1. `Amazon_Selling_Policies_and_Code_of_Conduct.pdf p.1` (score=0.6897)
   > Help / Policies, agreements, and guidelines / Programme Policies / Selling on Amazon Fee Schedule / Selling  Policies and Seller Code of Conduct   Selling Policies and Seller Code of Conduct   All sel
2. `Amazon_Seller_Code_of_Conduct.pdf p.2` (score=0.6522)
   > 2 Selling on Amazon Policies/Overview of the Amazon seller code of conduct Amazon requires sellers to act fairly and honestly on Amazon to ensure a safe buying and selling  experience. All sellers mus
3. `Amazon_Business_Solutions_Agreement.pdf p.19` (score=0.6258)
   > (b) the applicable Variable Closing Fee; (c) any Selling on Amazon Subscription Fees; (d) any  other applicable fees described in this Agreement (including any applicable Program Policies);  and (e) a

**Gold span search across the full parsed corpus:**

- `We may terminate or suspend this Agreement or any Service for any reason at any time by notice to you.` → FOUND in: Amazon_Business_Solutions_Agreement.pdf p.3

---

## q02: What survives after my Selling on Amazon Service Terms are terminated?

- query_type: semantic
- gold doc/page: Amazon_Business_Solutions_Agreement.pdf / p.20

**Top-3 retrieved chunks:**

1. `Amazon_Business_Solutions_Agreement.pdf p.3` (score=0.6932)
   > or (ii) if we permit a customer to withdraw from a transaction because an Amazon Site or Service  is unavailable following the commencement of a transaction.  3. Term and Termination.  The term of thi
2. `Amazon_Business_Solutions_Agreement.pdf p.15` (score=0.6200)
   > Selling on Amazon Service Terms  The Selling on Amazon Service ("Selling on Amazon") is a Service that allows you to offer  certain products and services directly on the Amazon Sites.  These Selling o
3. `Amazon_Business_Solutions_Agreement.pdf p.30` (score=0.5962)
   > the Units within thirty (30) days (or as otherwise specified in the applicable Program Policies)  after termination, then we may elect to return and/or dispose of the Units in whole or in part, as  pr

**Gold span search across the full parsed corpus:**

- `all rights and obligations of the Parties under these Selling on Amazon Service Terms with regard to such Amazon Site will be extinguished, except tha` → FOUND in: Amazon_Business_Solutions_Agreement.pdf p.20

---

## q03: What license do I grant Amazon over my product content and trademarks?

- query_type: semantic
- gold doc/page: Amazon_Business_Solutions_Agreement.pdf / p.3

**Top-3 retrieved chunks:**

1. `Amazon_Business_Solutions_Agreement.pdf p.3` (score=0.7566)
   > Materials without your consent to the extent that such use is allowable without a license from you  or your Affiliates under applicable Law (e.g., fair use under United States copyright law,  referent
2. `Amazon_Business_Solutions_Agreement.pdf p.14` (score=0.6559)
   > directly or indirectly, involved as a form of payment or exchange. Also, if the Elected Country is  the United States, Mexico, or Canada, as it is used in the Fulfillment by Amazon Service Terms,  thi
3. `Amazon_Business_Solutions_Agreement.pdf p.41` (score=0.5961)
   > this Agreement, you obtain no rights under this Agreement from us or our licensors to MWS,  MWS Materials, MWS Specifications, or the Amazon Network, including any related intellectual  property right

**Gold span search across the full parsed corpus:**

- `You grant us a royalty-free, non-exclusive, worldwide, perpetual, irrevocable right and license to use, reproduce, perform, display, distribute, adapt` → FOUND in: Amazon_Business_Solutions_Agreement.pdf p.3

---

## q05: What are the Handling and Storage Fees for Fulfillment by Amazon?

- query_type: keyword
- gold doc/page: Amazon_Business_Solutions_Agreement.pdf / p.27

**Top-3 retrieved chunks:**

1. `Amazon_Business_Solutions_Agreement.pdf p.24` (score=0.6023)
   > submitted by you; or (b) you may be charged the full amount of the estimated shipping costs  even if the carrier determines the weight to be less than that submitted by you. You will not use  carrier 
2. `Amazon_Business_Solutions_Agreement.pdf p.28` (score=0.5972)
   > customer, and we will report them to you. We will charge you (and you will pay us) a fee equal to  the amount of such charges to the customer. In the case of shipments of Units sold through the  Amazo
3. `Amazon_Business_Solutions_Agreement.pdf p.23` (score=0.5938)
   > 9.2) to fulfillment centers using discounted shipping rates that we may make available to you for  certain carriers. In such event, you will use the processes and supply the information that we  requi

**Gold span search across the full parsed corpus:**

- `You will pay us the applicable fees described in the applicable Fulfillment by Amazon Fee Schedule.` → FOUND in: Amazon_Business_Solutions_Agreement.pdf p.27

---

## q12: What control does Amazon have over the design of Amazon Sites and my listings?

- query_type: semantic
- gold doc/page: Amazon_Business_Solutions_Agreement.pdf / p.20

**Top-3 retrieved chunks:**

1. `Amazon_Selling_Policies_and_Code_of_Conduct.pdf p.1` (score=0.5988)
   > Help / Policies, agreements, and guidelines / Programme Policies / Selling on Amazon Fee Schedule / Selling  Policies and Seller Code of Conduct   Selling Policies and Seller Code of Conduct   All sel
2. `Amazon_Business_Solutions_Agreement.pdf p.15` (score=0.5952)
   > Program Policies), defamatory or obscene materials. You may not provide any information for, or  otherwise seek to offer any Excluded Products on any Amazon Sites; or provide any URL Marks  for use, o
3. `Amazon_Business_Solutions_Agreement.pdf p.11` (score=0.5800)
   >          If you register for or use the Marketplace Web Service, the Amazon Contracting Party is  the Contracting Party that provides the applicable Service you use in connection with  the Marketpla

**Gold span search across the full parsed corpus:**

- `We have the right in our sole discretion to determine the content, appearance, design, functionality, and all other aspects of the Amazon Sites, inclu` → FOUND in: Amazon_Business_Solutions_Agreement.pdf p.9, Amazon_Business_Solutions_Agreement.pdf p.20

---

## q21: Can I include a card in my package asking customers to buy directly from my website instead?

- query_type: semantic
- gold doc/page: Amazon_Seller_Code_of_Conduct.pdf / p.6

**Top-3 retrieved chunks:**

1. `Amazon_Business_Solutions_Agreement.pdf p.16` (score=0.4592)
   > exclusive rights to do so, and will remit them to you in accordance with these Selling on Amazon  Service Terms.  S-1.3 Shipping and Handling Charges. For Your Products ordered by customers on or thro
2. `Amazon_Business_Solutions_Agreement.pdf p.1` (score=0.4419)
   > name, address, phone number and e-mail address. We may at any time cease providing any or  all of the Services at our sole discretion and without notice.  2. Service Fee Payments; Receipt of Sales Pro
3. `Amazon_Business_Solutions_Agreement.pdf p.3` (score=0.4062)
   > Materials without your consent to the extent that such use is allowable without a license from you  or your Affiliates under applicable Law (e.g., fair use under United States copyright law,  referent

**Gold span search across the full parsed corpus:**

- `You may not attempt to circumvent the Amazon sales process or get Amazon customers to go to other websites.` → FOUND in: Amazon_Seller_Code_of_Conduct.pdf p.6

---
