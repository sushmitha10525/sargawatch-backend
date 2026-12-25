import bcrypt from "bcryptjs";

const plain = "0ff!cer@Watch2026#Care";
const hash = "$2b$10$domEtjP.AId0/rOb.t1OHuh0DUWErLITQESmBKa91ZRYA0Zi8XdjS";

(async () => {
  const match = await bcrypt.compare(plain, hash);
  console.log("Match result:", match);
})();
